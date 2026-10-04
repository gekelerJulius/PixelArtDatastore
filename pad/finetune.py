"""LoRA over both SigLIP2 towers, trained on the corpus's own (image, text) pairs.

Every judgement in this pipeline is a dot product against `emb_image`: notpix,
dupes, outliers, groups.sheetness, align, neighbours, search. SigLIP2 is
trained on photographs and web alt-text, and measured in-domain it is strong at
coarse grain (right-vs-wrong caption AUC 0.978) and weak at fine grain (single
tag AUC 0.68-0.76). That gap is the domain gap, and it is the verifier's, so no
better captioner can route around it.

The training data is a side effect of the corpus: 551,679 images carry text a
human wrote. What it is *not* is 551,679 usable pairs.

**The filter is a rank, not a cosine.** A text has to beat random images for
its own image. Measured against 32 random images per pair:

    source     pairs   true cos   null cos    lift   beats random
    dataset    21835      0.110      0.012   0.099          0.983
    alt        16809      0.124      0.017   0.107          0.933
    artist     41800      0.099      0.059   0.040          0.798
    title     529844      0.092      0.069   0.023          0.696

A randomly-paired *title* scores 0.069, which is above align.GATE (0.068): the
words "pixel art sprite pack" match every image in this corpus, so an absolute
cosine filters on phrasing rather than on content. It admits "Beginner pixel
artist looking for an indie dev to work with" (0.145) and drops "platinum band
ring vintage antique" (0.003). The null is source-dependent, which is also why
align.py refuses to compare its sources to each other.

**One text may supervise TEXT_CAP images.** artist_text above the gate is
33,890 pairs made of 1,647 distinct strings - a few thousand asset-pack blurbs
stamped across every sprite in the pack, each describing a sheet of 58 things
while the pair points at one of them. Uncapped they are the gradient.
"""
import json
import math
import re

import numpy as np

from . import util
from pathlib import Path

from .db import STORE

# Beat this fraction of 32 random images, or the pair is not supervision.
# 0.90 keeps 259,802 of 610,288 candidates; the survivors are the ones whose
# text names a subject ('Mecha-goblin idle animation', 'blue shoe study')
# rather than the making of it ('Was dithering a bad idea here?').
RANK_MIN = 0.90
TEXT_CAP = 8
NEGATIVES = 32

# pixelgpt ships its own split and bench.evalset already defaults to `test`, so
# the yardstick costs nothing to keep honest - it only has to be excluded here.
HELD_OUT = """SELECT i.id FROM images i LEFT JOIN image_side s ON s.image_id = i.id
    WHERE i.source='knownworld'
    OR (i.source='pixelgpt' AND s.meta->>'split' IN ('test','validation'))"""

# pixelgpt's artist_text is a copy of its own dataset caption - attrs.focus
# distils whatever raw_text() hands it, and for that source the only field is
# the caption. It is already here as `dataset`, so taking it again would train
# on the same pair twice under two names. Excluded by source, not by the
# 'caption_normalized: ' prefix those rows used to carry: the prefix was a
# labelling bug and the rows have been healed, which would have silently let
# 19,969 duplicates back in.
SOURCES = {
    "dataset": "SELECT image_id, text FROM captions WHERE model='dataset'",
    "artist": "SELECT s.image_id, s.artist_text FROM image_side s"
              " JOIN images i ON i.id = s.image_id"
              " WHERE s.artist_text <> '' AND i.source <> 'pixelgpt'",
    "title": "SELECT image_id, meta->>'title' FROM image_side"
             " WHERE NULLIF(meta->>'title','') IS NOT NULL",
    "alt": "SELECT image_id, meta->>'alt' FROM image_side"
           " WHERE NULLIF(meta->>'alt','') IS NOT NULL",
}

# One validation pass costs ~30s on 800 images, against ~4s/step of training,
# so every 250 steps is under 2% overhead and turns a 4.5h blind run into a
# curve. The first run had none, finished 0.018 worse on fine grain than the
# model it started from, and could not say at which step that happened.
VAL_N = 800
VAL_EVERY = 250
# Words on more than a fifth of the held-out captions are vocabulary, not
# content ("with", "face", "wooden"), so a negative drawn from the head is
# usually true of the image too and the metric measures how generic a phrase
# is. Measured: with unbanded negatives drawn across kinds, stock SigLIP2
# "scores" 0.9647 on style tags whose whole vocabulary is `pixel art`.
DF_BAND = (0.005, 0.20)
WORD = re.compile(r"[a-z]{3,}")
# Function words the frequency band does not catch on its own: at 800 captions
# "and" sits just under the 20% ceiling, and scoring an image against "and"
# measures nothing.
STOP = frozenset("and the with for from that this its has are was into out"
                 " over under near onto off per via not but".split())

# --- the image tower's pairs -------------------------------------------------
# `variants` proves copy and recolour exactly, so a family is a positive pair
# that cost no human and no model. The text pairs above needed RANK_MIN to
# separate supervision from phrasing; these need no filter of that kind, and
# exactly one of a different kind.
#
# INK is that one. Split by opaque fraction, the share of families whose weakest
# link loses to a random negative runs 26-31% below 5% ink, 44-47% at 5-20% and
# 70-80% at 20-50% (docs/measured/embedder.md § 14ba, three draws of 600). Below the
# floor "tell these two apart" means telling apart two almost-empty canvases,
# where the only thing to learn is the background - and those are 45% of the
# families, so uncapped they are the gradient in the same way asset-pack blurbs
# were for the text run.
INK_MIN = 0.05
# A family of 557 members offers 154k pairs. Best-inked first, for the same
# reason TEXT_CAP keeps a text's strongest images.
FAM_CAP = 4
# Weight on the anchor to the frozen base embedding. The image tower is the one
# `emb_image` stores and the one that *regressed* fine grain the only time it
# was adapted (§ 4), so it is trained on a leash: the base vectors are already
# in the store, which makes the anchor a table read rather than a second tower
# resident on a 12GB card.
DRIFT = 1.0
# The image-image head's temperature, and it may NOT be SigLIP's own. Its
# logit_scale (118) and logit_bias (-12.7) are calibrated on image-*text*
# cosines, which sit near 0.1; image-image cosines in this corpus sit at
# **0.79** off-diagonal because the space is a narrow cone (§ 14bb, mean vector
# norm 0.8264). Measured over four batches of 24 real family pairs, that
# mismatch puts **97% of the loss on ordinary unrelated pairs below 0.9 cos and
# exactly 0.000 on the positives** - a gradient that collapses the whole space
# rather than fixing the margin. Per batch of 24:
#
#     scale/bias           loss   positives   neg<0.90   neg>=0.95
#     siglip 118/-12.7  1826.40       0.000   1753.098      11.493
#     20/-17               8.157      0.120      6.740       0.259
#     40/-38 (@0.95)       1.079      0.649      0.147       0.099
#     60/-57.6 (@0.96)     1.156      0.992      0.015       0.073
#
# 40/-38 puts the decision boundary at cos 0.95 - above the background's p99
# (0.90) and below the positives' p50 (1.00) - and spends 60% of the loss on
# positives and 9% on the negatives that actually beat them. Fixed rather than
# learned, for train()'s reason: two free parameters can cut this loss by
# rescaling instead of by learning the domain.
PAIR_SCALE, PAIR_BIAS = 40.0, -38.0
# The margin is what selection reads, so its families cannot be ones the run
# trained on - and they cannot come from HELD_OUT either: knownworld and
# pixelgpt's test split hold **6** families between them, which is a coin toss
# rather than a metric. So this run holds out its own, by a deterministic slice
# of `the family group id` (~2% of 55,285 families) that `families()` drops and
# `marginset()` keeps.
MARGIN_MOD = 50
# ...and the background it is scored against is a fixed slice of the id space
# for the same reason, chosen so ~1,200 rows come off the front of the range.
BG_MOD = 811

CACHE = STORE / "trainpairs.npz"
# The text tower is 5.5 minutes of the build and the negatives pass is another
# 4; caching the halfway point separately means an interrupted build resumes
# instead of restarting. Long jobs here are killed by things that have nothing
# to do with them - a stopped session takes every process in its group with it,
# which is why run-all.sh puts the pipeline in a systemd scope.
TEXTCACHE = STORE / "trainpairs-text.npy"
ADAPTER = STORE / "emb_pixel"
# A separate name, never `emb_pixel`: that model is deployed, `align` scores the
# corpus with it, and its image tower being bit-identical to base is what makes
# 1.03M stored vectors valid. This one moves the image tower, so it invalidates
# them by construction and must be benchmarked under its own name before
# anything is re-embedded.
IMG_ADAPTER = STORE / "emb_pixel_img"
CKPT = STORE / "emb_pixel-ckpt"


def candidates(db):
    """(image_id, kind, text) for every human-written text in the store."""
    held = {r[0] for r in db.execute(HELD_OUT)}
    out = []
    for kind, sql in SOURCES.items():
        for i, t in db.execute(sql):
            if i not in held and (t := re.sub(r"\s+", " ", (t or "").strip())):
                out.append((i, kind, t))
    return out


def score(db, rows, batch=512):
    """Cosine and random-image rank for every candidate pair. Writes CACHE.

    One text forward per *distinct* text, exactly as align.run does it, then
    the negatives come out of the image matrix already on the card - the whole
    corpus is 845k x 1152, which is 1.9 GB in fp16.
    """
    import torch

    from . import embed

    texts = sorted({t for _, _, t in rows})
    if TEXTCACHE.exists() and (tv := np.load(TEXTCACHE)).shape[0] == len(texts):
        yield len(texts), len(texts)
    else:
        tv = np.empty((len(texts), 1152), np.float32)
        for i in range(0, len(texts), batch):
            tv[i:i + batch] = embed.query_text(texts[i:i + batch])
            yield i, len(texts)
        np.save(TEXTCACHE, tv)
    ti = {t: n for n, t in enumerate(texts)}

    iid, iv = [], []
    for r in db.execute("SELECT image_id, v FROM emb_image"):
        iid.append(r[0])
        iv.append(r[1].to_numpy().astype(np.float32))
    pos = {v: n for n, v in enumerate(iid)}
    rows = [r for r in rows if r[0] in pos]

    dev = util.device()
    IV = torch.from_numpy(np.vstack(iv)).to(dev, torch.float16)
    TV = torch.from_numpy(tv).to(dev, torch.float16)
    ids = np.array([i for i, _, _ in rows], np.int64)
    tix = np.array([ti[t] for _, _, t in rows], np.int64)
    prow = torch.tensor([pos[i] for i in ids], device=dev)
    rng = np.random.default_rng(0)
    cos = np.empty(len(rows), np.float32)
    rank = np.empty(len(rows), np.float32)
    for i in range(0, len(rows), 8192):
        sl = slice(i, min(i + 8192, len(rows)))
        t = TV[torch.from_numpy(tix[sl]).to(dev)]
        true = (t * IV[prow[sl]]).sum(1)
        neg = torch.from_numpy(
            rng.integers(0, len(iid), (sl.stop - sl.start, NEGATIVES))).to(dev)
        nc = torch.einsum("bd,brd->br", t, IV[neg])
        cos[sl] = true.float().cpu().numpy()
        rank[sl] = (true[:, None] > nc).float().mean(1).cpu().numpy()
        yield len(texts) + i, len(texts) + len(rows)

    np.savez_compressed(CACHE, ids=ids, tix=tix, cos=cos, rank=rank,
                        kinds=np.array([k for _, k, _ in rows]),
                        texts=np.array(texts, dtype=object))


def dataset(db, rank_min=RANK_MIN, cap=TEXT_CAP):
    """[(path, text)] - the pairs that survive the rank filter and the cap.

    Best rank first so the cap keeps a text's strongest images, not its first.
    """
    d = np.load(CACHE, allow_pickle=True)
    ids, tix, rank, texts = d["ids"], d["tix"], d["rank"], d["texts"]
    paths = dict(db.execute("SELECT id, COALESCE(clean_path, path) FROM images"))
    seen, out = {}, []
    for j in np.argsort(-rank):
        if rank[j] < rank_min:
            break
        t = int(tix[j])
        if seen.get(t, 0) >= cap:
            continue
        seen[t] = seen.get(t, 0) + 1
        out.append((paths[int(ids[j])], str(texts[t])))
    return out


def families(db, ink_min=INK_MIN, cap=FAM_CAP, held=True):
    """[(id_a, path_a, id_b, path_b)] - positive pairs from proved variants.

    Held out by the same rule the text run uses, so a model trained here is
    still scored on images neither run has seen.
    """
    skip = {r[0] for r in db.execute(HELD_OUT)} if held else set()
    rows = db.execute(
        "SELECT m.group_id, i.id, i.clean_path, 1.0 - i.alpha_ratio FROM images i"
        " JOIN membership m ON m.image_id = i.id"
        " JOIN groups g ON g.id = m.group_id AND g.kind IN ('copy', 'variant')"
        f" WHERE i.clean_path IS NOT NULL AND m.group_id % {MARGIN_MOD} <> 0"
    ).fetchall()
    fam = {}
    for v, i, path, ink in rows:
        if i not in skip:
            fam.setdefault(v, []).append((ink, i, path))
    out = []
    for members in fam.values():
        members.sort(reverse=True)          # best-inked first
        if len(members) < 2 or members[0][0] < ink_min:
            continue
        for k in range(min(cap, len(members) - 1)):
            (_, ia, pa), (_, ib, pb) = members[k], members[k + 1]
            out.append((ia, pa, ib, pb))
    # Shuffled here, not left in group id order: `--limit` slices the front of
    # this list, and group id runs with ingest, so an unshuffled prefix is one
    # source. The kill-gate run is a limited one by definition, so the bug would
    # land exactly where it is least visible - a smoke test still passes, and
    # the number that comes back is about `hf:lpc-4view` rather than the corpus.
    rng = np.random.default_rng(0)
    return [out[i] for i in rng.permutation(len(out))]


def marginset(db, n=150, background=1200, seed=1):
    """Reserved families plus a fixed background, for § 14ba's margin.

    This is the metric the run exists to move, so it is the one selection reads.
    `tag_auc` is the guard rather than the objective here: an image tower picked
    for the highest tag AUC is the one that moved least, which for this run is
    the null result dressed as a win.
    """
    rng = np.random.default_rng(seed)
    fam = {}
    for v, i, path in db.execute(
            "SELECT m.group_id, i.id, i.clean_path FROM images i"
            " JOIN membership m ON m.image_id = i.id"
            " JOIN groups g ON g.id = m.group_id AND g.kind IN ('copy', 'variant')"
            f" WHERE i.clean_path IS NOT NULL AND m.group_id % {MARGIN_MOD} = 0"):
        fam.setdefault(v, []).append((i, path))
    fam = [m for m in fam.values() if len(m) >= 2]
    fam = [fam[i] for i in rng.permutation(len(fam))[:n]]
    # The background must not contain a member of a family being scored, or the
    # "negative" that beats it is its own sibling.
    own = {i for m in fam for i, _ in m}
    # A deterministic slice of the id space, not `ORDER BY random()` and not an
    # index into the id list. sqlite's random() takes no seed, so two runs
    # scored themselves against different backgrounds and the same untrained
    # model read 29.3% and 28.0% - a 1.3-point wobble sitting inside the number
    # the runs are compared on, and a third of what the first run's whole
    # tag-AUC cost was. Seeding a permutation is not enough either: `clean_path`
    # is still being filled (1,017,556 -> 1,017,814 inside five minutes, from a
    # reclean job in another session), so the *list* being indexed grows under
    # the metric. `id % BG_MOD` is stable against both.
    bg = db.execute(
        "SELECT id, clean_path FROM images WHERE clean_path IS NOT NULL"
        f" AND id % {BG_MOD} = 0 ORDER BY id LIMIT ?",
        (background + len(own),)).fetchall()
    bg = [(i, p) for i, p in bg if i not in own][:background]
    paths, index = [], []
    for m in fam:
        index.append(list(range(len(paths), len(paths) + len(m))))
        paths += [p for _, p in m]
    nb = len(paths)
    paths += [p for _, p in bg]
    return {"paths": paths, "fams": index, "bg": slice(nb, len(paths))}


def violating(V, ms):
    """Share of families whose weakest internal link loses to the background.

    Split out from `margin` so the ranking can be tested without a card: it is
    the whole metric, and getting `min`/`max` the wrong way round would read as
    a training run that worked.
    """
    B = V[ms["bg"]]
    bad = 0
    for m in ms["fams"]:
        S = V[m] @ V[m].T
        S.fill_diagonal_(-2)
        bad += float(S.max(1).values.min()) <= float((V[m] @ B.T).max())
    return bad / max(len(ms["fams"]), 1)


def margin(model, proc, ms, batch=32):
    """Fraction of held-out families whose weakest link loses to the background.

    42% on stock `emb_image` over the corpus (§ 14ba). Lower is better, and a
    run that does not move it has not done the thing it was booked for.
    """
    import torch

    from .caption import prepare

    was = model.training
    model.eval()
    try:
        with torch.no_grad():
            v = []
            for i in range(0, len(ms["paths"]), batch):
                ims = [im for p in ms["paths"][i:i + batch] if (im := prepare(p))]
                px = proc(images=ims, return_tensors="pt")["pixel_values"]
                f = model.get_image_features(
                    pixel_values=px.to("cuda", torch.bfloat16))
                f = f if torch.is_tensor(f) else f.pooler_output
                v.append(torch.nn.functional.normalize(f, dim=-1).float())
            V = torch.cat(v)
    finally:
        model.train(was)
    return violating(V, ms)


def outdir(limit=None):
    """Where a run's merged model lands. A smoke run must not land on the real
    path: one did, merging 50 steps over the 4,061-step model, and there was no
    copy because checkpointing was the feature being smoke-tested."""
    return ADAPTER.with_name(ADAPTER.name + "-smoke") if limit else ADAPTER


def _auc(pos, neg):
    """Mann-Whitney U over n*m. sklearn for one number is out of proportion."""
    from scipy.stats import rankdata

    r = rankdata(np.r_[pos, neg])[:len(pos)]
    return float((r.sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def valset(db, n=VAL_N, seed=0):
    """Held-out images with a whole caption and the single words inside it.

    Two metrics because they move in opposite directions, which is the whole
    lesson of the first run: adapting both towers took right-vs-wrong caption
    AUC 0.961 -> 0.998 while taking single-word AUC down. Watching only the
    loss, or only the caption metric, sees a triumph.

    Both come from `captions.model='dataset'`, which is human ground truth.
    wd-tagger would give 5x the pairs and cannot be trusted to supply them: it
    is a booru tagger run out of domain at thresh 0.35 with the confidences
    discarded, and it labels one sprite `frog, lizard, bulbasaur, lapras,
    elephant`. Roughly half its rows carry a tag that is simply wrong, which
    for a metric means every difference is attenuated toward 0.5 - measured,
    the image tower's regression reads -0.018 on wd-tagger tags and -0.070 on
    the small clean set.
    """
    import collections

    rows = db.execute(
        "SELECT i.clean_path, c.text FROM images i"
        " JOIN captions c ON c.image_id = i.id AND c.model='dataset'"
        f" WHERE i.clean_path IS NOT NULL AND i.id IN ({HELD_OUT})").fetchall()
    rng = np.random.default_rng(seed)
    rows = [rows[i] for i in rng.permutation(len(rows))[:n]]
    words = [set(WORD.findall(c.lower())) - STOP for _, c in rows]
    df = collections.Counter()
    for w in words:
        df.update(w)
    keep = {t for t, c in df.items()
            if DF_BAND[0] * len(rows) <= c <= DF_BAND[1] * len(rows)}
    tags = sorted(keep)
    tidx = {t: i for i, t in enumerate(tags)}
    pairs = np.array([(i, tidx[t]) for i, w in enumerate(words)
                      for t in w if t in tidx])
    truth = {(a, b) for a, b in pairs}
    neg = np.empty(len(pairs), int)
    for k, i in enumerate(pairs[:, 0]):
        j = rng.integers(len(tags))
        while (i, j) in truth:
            j = rng.integers(len(tags))
        neg[k] = j
    return {"paths": [r[0] for r in rows], "caps": [r[1] for r in rows],
            "tags": tags, "pairs": pairs, "neg": neg,
            "wrong": (np.arange(len(rows))
                      + rng.integers(1, len(rows), len(rows))) % len(rows)}


def validate(model, proc, tok, val, batch=32):
    """(caption AUC, tag AUC) for the model as it stands. Restores train mode.

    Runs on the live model rather than a reloaded checkpoint, so it sees the
    adapter without paying 2.2GB of merge-and-save per validation.
    """
    import torch

    from .caption import prepare

    def pooled(x):
        # A PeftModel forwards get_*_features to the wrapped tower, which
        # returns BaseModelOutputWithPooling rather than the projected tensor
        # the unwrapped SiglipModel hands back.
        return x if torch.is_tensor(x) else x.pooler_output

    was = model.training
    model.eval()
    try:
        with torch.no_grad():
            iv = []
            for i in range(0, len(val["paths"]), batch):
                ims = [im for p in val["paths"][i:i + batch]
                       if (im := prepare(p))]
                px = proc(images=ims, return_tensors="pt")["pixel_values"]
                v = pooled(model.get_image_features(
                    pixel_values=px.to("cuda", torch.bfloat16)))
                iv.append(torch.nn.functional.normalize(v, dim=-1).float().cpu())
            iv = torch.cat(iv).numpy()

            def text(strings):
                out = []
                for i in range(0, len(strings), 128):
                    b = tok(strings[i:i + 128], padding="max_length",
                            max_length=64, truncation=True, return_tensors="pt")
                    v = pooled(
                        model.get_text_features(input_ids=b["input_ids"].cuda()))
                    out.append(
                        torch.nn.functional.normalize(v, dim=-1).float().cpu())
                return torch.cat(out).numpy()

            tc, tt = text(val["caps"]), text(val["tags"])
    finally:
        model.train(was)
    cap = _auc(np.einsum("ij,ij->i", iv, tc),
               np.einsum("ij,ij->i", iv, tc[val["wrong"]]))
    p = val["pairs"]
    tag = _auc(np.einsum("ij,ij->i", iv[p[:, 0]], tt[p[:, 1]]),
               np.einsum("ij,ij->i", iv[p[:, 0]], tt[val["neg"]]))
    return cap, tag



def _trainable(model, lr, steps):
    """(optimiser, schedule, steps) for a PEFT-wrapped model, checkpointing on.

    Call it after the PEFT wrap: enabled before it, checkpointing covers the
    base modules the LoRA layers are not inside. Non-reentrant, because the
    reentrant implementation skips a segment whose inputs do not require grad -
    which is every segment here, since only the adapters train. Either mistake
    gives back no memory at all, and batch 24 then OOMs on a 12GB card with
    78 MiB left to allocate. And `.train()`: from_pretrained hands back a model
    in eval mode, and transformers guards every checkpointed block with `if
    self.gradient_checkpointing and self.training` - the flag is set on all 54
    encoder layers, reports enabled, and is skipped on every forward: batch 8
    peaked at 9.66 GiB instead of 2.92.
    """
    import torch
    model.gradient_checkpointing_enable(
        gradient_checkpointing_kwargs={"use_reentrant": False})
    model.train()
    model.print_trainable_parameters()
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=lr)
    return opt, torch.optim.lr_scheduler.OneCycleLR(opt, lr, total_steps=steps or 1), steps


def _epoch(rows, batch, ep):
    """One epoch of full batches of `rows`, shuffled. Seeded by epoch, not a
    constant: one rng(0) per epoch replays the same order every time, which for
    a contrastive loss also means the same negatives in the same batches."""
    order = np.random.default_rng(ep).permutation(len(rows))
    return ([rows[i] for i in order[i:i + batch]]
            for i in range(0, len(rows) - batch + 1, batch))


def train(db, epochs=1, batch=48, lr=1e-4, r=16, workers=6, limit=None,
          freeze_image=False, val_every=VAL_EVERY, patience=4):
    """LoRA on both towers with SigLIP's own sigmoid loss. Yields progress.

    The sigmoid loss is what makes this fit a 4070 at all: it is pairwise, so
    it does not need the five-figure batch InfoNCE wants to see enough
    negatives. transformers computes it itself under return_loss - there is no
    reason to reimplement a loss the library ships.

    logit_scale and logit_bias stay frozen. They are calibrated on four billion
    pairs and this run sees 193k; letting them move lets the model cut the loss
    by rescaling rather than by learning the domain.
    """
    import torch
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModel, AutoProcessor, AutoTokenizer

    from .caption import prepare
    from .embed import IMAGE_MODEL
    from .util import tmap

    rows = dataset(db)
    out = outdir(limit)
    if limit:
        rows = rows[:limit]
    model = AutoModel.from_pretrained(IMAGE_MODEL, dtype=torch.bfloat16).cuda()
    proc = AutoProcessor.from_pretrained(IMAGE_MODEL)
    tok = AutoTokenizer.from_pretrained(IMAGE_MODEL)
    # Crossing the two runs' towers says which one moved: with the base image
    # tower, the adapted *text* tower scores 0.6226 against base 0.6247 on
    # single tags (CI [-0.0055, +0.0012], indistinguishable) while lifting
    # caption AUC 0.961 -> 0.989. With the adapted image tower it is 0.6110,
    # CI [-0.0193, -0.0080]. The whole regression is the image tower, which is
    # also the only tower `emb_image` stores - so freezing it both protects
    # every downstream threshold and costs almost none of the gain.
    targets = (r"text_model\..*\.(q_proj|k_proj|v_proj|out_proj)" if freeze_image
               else ["q_proj", "k_proj", "v_proj", "out_proj"])
    model = get_peft_model(model, LoraConfig(
        r=r, lora_alpha=2 * r, lora_dropout=0.05, bias="none",
        # Both towers by default: the domain gap is in the text tower too
        # ("sprite sheet", "tileset", "16x16" mean nothing to a model trained
        # on alt-text).
        target_modules=targets))
    opt, sched, steps = _trainable(model, lr, epochs * (len(rows) // batch))

    def prep(chunk):
        # a file that will not decode loses itself, not the batch - the same
        # rule embed.image_batches follows, for the same reason
        got = [(t, im) for p, t in chunk if (im := prepare(p))]
        if len(got) < 2:      # a pairwise loss needs a pair
            return None
        return (proc(images=[im for _, im in got], return_tensors="pt"),
                tok([t for t, _ in got], padding="max_length", max_length=64,
                    truncation=True, return_tensors="pt"))

    val = valset(db) if val_every else None
    best, bad, done = None, 0, 0
    if val:
        # Step 0, before any gradient: without it a run reports capAUC 0.9611
        # and nothing to compare it against, and the numbers in the docs came
        # from a valset that has since changed (wd-tagger tags -> human caption
        # content words), so they are not the baseline either. One validate()
        # call, and every run explains itself.
        yield 0, steps, float("nan"), validate(model, proc, tok, val)
    CKPT.mkdir(parents=True, exist_ok=True)

    def checkpoint(step, tag):
        """The adapter, not the merge: 32MB against 2.2GB, so it is affordable
        every few hundred steps and a crash costs one interval, not the run."""
        model.save_pretrained(str(CKPT / f"step{step}"))
        (CKPT / f"step{step}" / "metric.json").write_text(
            json.dumps({"step": step, "tag_auc": tag}))

    for ep in range(epochs):
        for got in tmap(prep, _epoch(rows, batch, ep), workers):
            if got is None:
                continue
            px, ids = got
            # not `out`: that name holds the output directory this function
            # returns, and shadowing it turned save_pretrained(out) into
            # save_pretrained(SiglipOutput) after four hours of training.
            fwd = model(input_ids=ids["input_ids"].cuda(),
                        pixel_values=px["pixel_values"].to("cuda", torch.bfloat16),
                        return_loss=True)
            fwd.loss.backward()
            opt.step()
            sched.step()
            opt.zero_grad(set_to_none=True)
            done += 1
            metrics = None
            if val_every and done % val_every == 0:
                cap, tag = validate(model, proc, tok, val)
                metrics = (cap, tag)
                checkpoint(done, tag)
                # Selection is on fine grain, not on the loss and not on the
                # caption metric: those two agreed with each other and with
                # nothing that mattered for the whole of the first run.
                if best is None or tag > best[1]:
                    best, bad = (done, tag), 0
                else:
                    bad += 1
                    if bad >= patience:
                        yield done, steps, fwd.loss.item(), metrics
                        break
            yield done, steps, fwd.loss.item(), metrics
        else:
            continue
        break

    # The best checkpoint by fine grain, not the last step. OneCycle anneals to
    # a near-zero LR, so the final weights are wherever the last few hundred
    # noisy batches left the model, which is not where it was best.
    if best and best[0] != done:
        from peft import PeftModel

        model = model.unload()
        model = PeftModel.from_pretrained(model, str(CKPT / f"step{best[0]}"))
    # merged, not an adapter: embed._load calls AutoModel.from_pretrained and a
    # merged directory needs no branch there, in bench, or in any consumer.
    model.merge_and_unload().save_pretrained(out)
    proc.save_pretrained(out)
    tok.save_pretrained(out)
    return out


def train_image(db, epochs=1, batch=24, lr=2e-5, r=16, workers=6, limit=None,
                drift=DRIFT, val_every=VAL_EVERY, patience=4, base=None):
    """LoRA on the *image* tower, supervised by variant families. Yields progress.

    The other half of entry 1. The text run is finished and saturated - 2.08x
    the pairs moved caption AUC by 0.001 (§ 14ax) - and what is left is the
    tower `emb_image` actually stores. It had no training script because it had
    no per-image supervision: wd-tagger's tags are a frequency prior (§ 14u) and
    the answer key is 1,097 images. `variants` is the supervision, and it was
    already in the store.

    Three things differ from `train()` and each is a measurement, not a taste:

    * **The loss is image-image.** SigLIP's own sigmoid loss, but over a batch
      of family pairs rather than (image, text). `return_loss` cannot be used -
      it is the cross-modal one - so it is written out here, ~6 lines, at
      `PAIR_SCALE`/`PAIR_BIAS` rather than at SigLIP's own temperature, which
      is calibrated for a cosine range this head does not operate in.
    * **A drift anchor, free.** The base image embedding of every training image
      is already in `emb_image`, so anchoring costs a table read instead of a
      second 1.14B-param tower on a 12GB card. Without it this is the run that
      took fine grain 0.6247 -> 0.6110 (§ 4).
    * **Selection is on the margin, guarded by tag AUC.** Picking the highest
      tag AUC picks the tower that moved least.

    `lr` is 5x below the text run's: the image tower starts from weights that
    every stored vector and five calibrated thresholds already depend on.
    """
    import torch
    import torch.nn.functional as F
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModel, AutoProcessor, AutoTokenizer

    from .caption import prepare
    from .embed import IMAGE_MODEL
    from .util import tmap

    rows = families(db)
    out = (IMG_ADAPTER.with_name(IMG_ADAPTER.name + "-smoke") if limit
           else IMG_ADAPTER)
    if limit:
        rows = rows[:limit]
    # `emb_pixel` and not stock SigLIP2: its text tower is worth capAUC 0.9926
    # against 0.9612 and its image tower is bit-identical to base, so starting
    # here keeps the finished half and adapts the unfinished one.
    base = base or (str(ADAPTER) if ADAPTER.exists() else IMAGE_MODEL)
    # PAD_DEVICE, so a shape bug is found on the E-cores while the pipeline
    # still holds the card, not in the middle of the window booked to measure
    # this. `--val-every 0` for that run: validate() and margin() are cuda-only.
    dev = util.device()
    dtype = torch.bfloat16 if dev == "cuda" else torch.float32
    model = AutoModel.from_pretrained(base, dtype=dtype).to(dev)
    proc = AutoProcessor.from_pretrained(base)
    tok = AutoTokenizer.from_pretrained(base)

    anchor = {}
    if drift:
        want = {i for r in rows for i in (r[0], r[2])}
        for i, blob in db.execute("SELECT image_id, v FROM emb_image"):
            if i in want:
                anchor[i] = blob.to_numpy().astype(np.float32)
        print(f"  drift anchor: {len(anchor)} of {len(want)} images have a base vector")

    model = get_peft_model(model, LoraConfig(
        r=r, lora_alpha=2 * r, lora_dropout=0.05, bias="none",
        target_modules=r"vision_model\..*\.(q_proj|k_proj|v_proj|out_proj)"))
    # After the PEFT wrap, for `_trainable`'s reasons. Checkpointing stays on
    # for CPU too: turning it off to make a smoke run finish took the
    # E-core run from a 15-minute timeout to 14.5GB of activations and a kill,
    # because 27 layers x 729 tokens x batch 8 in float32 is what it was buying
    # back. A CPU smoke uses `--batch 2`, not a different memory policy.
    opt, sched, steps = _trainable(model, lr, epochs * (len(rows) // batch))

    def prep(chunk):
        # A pair loses itself, not the batch, and it loses *both* halves: a
        # positive whose partner failed to decode would sit in the batch as a
        # row with no true column, which the sigmoid loss reads as "this image
        # matches nothing" and trains on.
        got = [(ia, a, ib, b) for ia, pa, ib, pb in chunk
               if (a := prepare(pa)) is not None and (b := prepare(pb)) is not None]
        if len(got) < 2:
            return None
        ims = [im for _, a, _, b in got for im in (a, b)]
        # interleaved, to match `ims` above and the e[0::2]/e[1::2] split below.
        return ([x for ia, _, ib, _ in got for x in (ia, ib)],
                proc(images=ims, return_tensors="pt"))

    val = valset(db) if val_every else None
    ms = marginset(db) if val_every else None
    best, bad, done = None, 0, 0
    if val:
        yield 0, steps, float("nan"), (*validate(model, proc, tok, val), margin(model, proc, ms))
    CKPT.mkdir(parents=True, exist_ok=True)

    def feats(px):
        f = model.get_image_features(
            pixel_values=px["pixel_values"].to(dev, dtype))
        f = f if torch.is_tensor(f) else f.pooler_output
        return F.normalize(f.float(), dim=-1)

    for ep in range(epochs):
        for got in tmap(prep, _epoch(rows, batch, ep), workers):
            if got is None:
                continue
            ids, px = got
            e = feats(px)
            a, b = e[0::2], e[1::2]
            # SigLIP's sigmoid loss, image-image: +1 on the diagonal, -1 off it.
            n = len(a)
            z = 2 * torch.eye(n, device=e.device) - 1
            loss = -F.logsigmoid(
                z * (PAIR_SCALE * a @ b.T + PAIR_BIAS)).sum() / n
            if drift:
                base_v = torch.tensor(
                    np.array([anchor[i] for i in ids if i in anchor]),
                    device=e.device)
                if len(base_v):
                    keep = [k for k, i in enumerate(ids) if i in anchor]
                    base_v = F.normalize(base_v, dim=-1)
                    loss = loss + drift * (1 - (e[keep] * base_v).sum(-1)).mean()
            loss.backward()
            opt.step()
            sched.step()
            opt.zero_grad(set_to_none=True)
            done += 1
            metrics = None
            if val_every and done % val_every == 0:
                cap, tag = validate(model, proc, tok, val)
                viol = margin(model, proc, ms)
                metrics = (cap, tag, viol)
                model.save_pretrained(str(CKPT / f"img{done}"))
                (CKPT / f"img{done}" / "metric.json").write_text(json.dumps(
                    {"step": done, "cap_auc": cap, "tag_auc": tag, "violating": viol}))
                # Lower is better, and tag AUC is a floor rather than a target:
                # a tower that wins the margin by forgetting what a sprite is
                # has moved the number this run was booked for and broken the
                # eleven stages that read `emb_image`.
                if best is None or (viol < best[1] and tag >= best[2] - 0.01):
                    best, bad = (done, viol, tag), 0
                else:
                    bad += 1
                    if bad >= patience:
                        yield done, steps, loss.item(), metrics
                        break
            yield done, steps, loss.item(), metrics
        else:
            continue
        break

    if best and best[0] != done:
        from peft import PeftModel

        model = model.unload()
        model = PeftModel.from_pretrained(model, str(CKPT / f"img{best[0]}"))
    model.merge_and_unload().save_pretrained(out)
    proc.save_pretrained(out)
    tok.save_pretrained(out)
    return out


# --- the image tower on content ------------------------------------------------
# Entry 101 ran out of heads: a linear head on stored SigLIP2 vectors reads the
# chip deck at 0.847, an MLP at 0.854 [bound +0.018], and qwen3-vl itself at
# 0.889 - so what is left is in the vector. This run moves the vector toward
# content with the two kinds of label the corpus now has in bulk: captions
# that describe the drawing (merged, qwen3-vl - not the titles the text run
# had) and qwen3-vl's P(yes) over 2,000 nouns on 50k images.
CONTENT_ADAPTER = STORE / "emb_pixel_content"
CAPTIONERS = ("merged", "qwen3-vl")
CARD = "content:card"      # probes/content_chips.py's deck marker
NOUN_VAL = 2000


def content_rows(db, noun_ids):
    """(noun rows, caption rows, held rows).

    noun rows [(id, path, text, k)] - k indexes the label matrix; caption rows
    [(id, path, text, -1)]; held [(id, path, text, k)] - the last 10% of the
    md5-ordered label rows, which is content_distill's early-stopping slice, so
    neither the tower nor the head refit on its vectors has trained on them.

    The deck's cards are out, and so is every member of their copy/variant
    families: a recolour of a card is the card (entry 91's leak).
    """
    ids = [int(i) for i in noun_ids]
    cut = len(ids) * 9 // 10
    skip = {r[0] for r in db.execute(HELD_OUT)}
    skip |= {r[0] for r in db.execute("SELECT image_id FROM image_facts WHERE attr = ?", (CARD,))}
    skip |= {r[0] for r in db.execute(
        "SELECT m2.image_id FROM image_facts f"
        " JOIN membership m1 ON m1.image_id = f.image_id"
        " JOIN groups g ON g.id = m1.group_id AND g.kind IN ('copy', 'variant')"
        " JOIN membership m2 ON m2.group_id = m1.group_id WHERE f.attr = ?", (CARD,))}
    # one caption per image, drawn at random between the captioners: two rows
    # of one image in a batch would each be the other's false negative
    rng = np.random.default_rng(0)
    cap = {}
    for i, path, text in db.execute(
            "SELECT c.image_id, i.clean_path, c.text FROM captions c JOIN images i ON i.id = c.image_id"
            " WHERE c.model = ANY(?) AND i.state = 'live' AND i.clean_path IS NOT NULL"
            " AND c.text <> ''", (list(CAPTIONERS),)):
        if i not in skip and (i not in cap or rng.random() < 0.5):
            cap[i] = (path, text)
    pos = {i: k for k, i in enumerate(ids)}
    noun = [(i, *cap[i], pos[i]) for i in ids[:cut] if i in cap]
    held = [(i, *cap[i], pos[i]) for i in ids[cut:] if i in cap][:NOUN_VAL]
    taken = set(ids)
    caps = [(i, p, t, -1) for i, (p, t) in cap.items() if i not in taken]
    return noun, caps, held


def train_content(db, nouns, steps=2700, batch=48, lr=2e-5, r=16, workers=6,
                  drift=4.0, noun_w=None, val_every=VAL_EVERY, patience=4, limit=None,
                  noun_text=None):
    """LoRA on the image tower, on captions and noun P(yes). Yields progress.

    Half of each batch is a labelled row (caption + 2,000 P(yes)), half a
    caption-only row. Three terms:

    * SigLIP's sigmoid image-text loss against `emb_pixel`'s text tower,
      frozen - its texts are encoded once, so the step is image-only. The
      text tower is the finished half (capAUC 0.9926, § 14ax).
    * BCE of a linear noun head against P(yes), summed over the vocabulary
      and weighted to equal the caption loss on the first batch. The head is
      warm-started on the stored vectors, or its first hundred steps would
      push the tower with a random head's gradient.
    * § 14bi's leash to the stored vector, at its drift=4 (0.010 of tag AUC
      where drift=1 cost 0.039).
    * With `noun_text` (the label file's vocabulary, in column order): the
      same P(yes) through the frozen text tower - SigLIP's own sigmoid of
      scale*cos(image, text(noun)) + bias, also weighted to the caption loss
      on the first batch. The head above learns nouns in its own coordinates,
      which the text tower never sees: run 1 bought -3% held noun BCE and paid
      tag AUC 0.9252 -> 0.9166 for it. This puts the nouns where text search
      reads them. Writes emb_pixel_content2, so both runs face the gate.

    Selection is held-out noun BCE - the label the gate's head is fit on -
    with tag AUC as a floor; never the chip deck, which is the gate.
    """
    import torch
    import torch.nn.functional as F
    from peft import LoraConfig, PeftModel, get_peft_model
    from transformers import AutoModel, AutoProcessor, AutoTokenizer

    from .caption import prepare
    from .embed import IMAGE_MODEL
    from .suspects import vectors
    from .util import tmap

    z = np.load(nouns)
    S, X0 = z["S"], z["X"]
    noun, caps, held = content_rows(db, z["ids"])
    steps = limit or steps
    bn = batch // 2
    noun = noun[:steps * bn] if limit else noun
    rng = np.random.default_rng(0)
    caps = [caps[i] for i in rng.permutation(len(caps))[:steps * (batch - bn)]]
    print(f"  {len(noun):,} labelled rows, {len(caps):,} caption rows drawn, {len(held):,} held",
          flush=True)
    out = CONTENT_ADAPTER.with_name(CONTENT_ADAPTER.name + ("2" if noun_text else "")
                                    + ("-smoke" if limit else ""))
    base = str(ADAPTER) if ADAPTER.exists() else IMAGE_MODEL
    dev = util.device()
    dtype = torch.bfloat16 if dev == "cuda" else torch.float32
    model = AutoModel.from_pretrained(base, dtype=dtype).to(dev)
    proc = AutoProcessor.from_pretrained(base)
    tok = AutoTokenizer.from_pretrained(base)
    scale, bias = model.logit_scale.exp().item(), model.logit_bias.item()

    def pooled(x):
        return x if torch.is_tensor(x) else x.pooler_output

    rows = noun + caps
    # held too: noun_bce feeds them through the same prep, which looks every
    # text up - and the first GPU run died on that KeyError at step 0
    texts = sorted({t for _, _, t, _ in rows + held})
    tix = {t: j for j, t in enumerate(texts)}
    T = []
    model.eval()
    with torch.no_grad():
        for s in range(0, len(texts), 256):
            b = tok(texts[s:s + 256], padding="max_length", max_length=64,
                    truncation=True, return_tensors="pt")
            T.append(F.normalize(pooled(model.get_text_features(
                input_ids=b["input_ids"].to(dev))).float(), dim=-1).half().cpu())
            if s % 25600 == 0:
                print(f"  texts {s:,}/{len(texts):,}", flush=True)
    T = torch.cat(T)
    NT = None
    if noun_text:
        V = json.loads(Path(noun_text).read_text())["wide"]
        assert len(V) == S.shape[1], f"{len(V)} nouns for {S.shape[1]} label columns"
        with torch.no_grad():
            b = tok(V, padding="max_length", max_length=64, truncation=True, return_tensors="pt")
            NT = F.normalize(pooled(model.get_text_features(
                input_ids=b["input_ids"].to(dev))).float(), dim=-1)
        text_w = None
        # Its own scale and bias, trained, as SigLIP trains them: with the
        # model's pair fixed the smoke run's term started at 75.9 against the
        # head's 8.6, and a mismatch two numbers can absorb would otherwise be
        # paid for by bending every image vector
        tsb = torch.nn.Parameter(torch.tensor([math.log(scale), bias], device=dev))
    anchor = vectors(db, [i for i, *_ in rows]) if drift else {}
    print(f"  drift anchor: {len(anchor):,} of {len(rows):,}", flush=True)

    # Standardised input and a bias at each noun's base rate, as
    # content_distill fits it: on unit vectors (entries ~0.03) from a zero
    # bias, ten epochs left the smoke run's head at BCE 0.63 - chance.
    ks = np.array([k for *_, k in noun])
    Xw, Sw = torch.from_numpy(X0[ks]).to(dev), torch.from_numpy(S[ks]).to(dev)
    Xw = F.normalize(Xw, dim=-1)
    mu, sd = Xw.mean(0), Xw.std(0) + 1e-6
    lin = torch.nn.Linear(X0.shape[1], S.shape[1]).to(dev)
    with torch.no_grad():
        lin.bias.copy_(torch.logit(Sw.mean(0).clamp(1e-4, 1 - 1e-4)))

    def head(e):
        return lin((e - mu) / sd)

    hopt = torch.optim.AdamW(lin.parameters(), lr=1e-3, weight_decay=1e-2)
    for ep in range(30):
        for b in torch.randperm(len(Xw), device=dev).split(1024):
            loss = F.binary_cross_entropy_with_logits(head(Xw[b]), Sw[b])
            hopt.zero_grad()
            loss.backward()
            hopt.step()
    print(f"  noun head warm-started on stored vectors, BCE {loss.item():.4f}", flush=True)
    if NT is not None:
        topt = torch.optim.Adam([tsb], lr=1e-2)
        for ep in range(30):
            for b in torch.randperm(len(Xw), device=dev).split(1024):
                loss = F.binary_cross_entropy_with_logits(
                    tsb[0].exp() * Xw[b] @ NT.T + tsb[1], Sw[b], reduction="sum") / len(b)
                topt.zero_grad()
                loss.backward()
                topt.step()
        print(f"  noun-text scale {tsb[0].exp().item():.1f} bias {tsb[1].item():.2f}"
              f" warm-started, loss {loss.item():.3f}", flush=True)
    del Xw, Sw

    model = get_peft_model(model, LoraConfig(
        r=r, lora_alpha=2 * r, lora_dropout=0.05, bias="none",
        target_modules=r"vision_model\..*\.(q_proj|k_proj|v_proj|out_proj)"))
    opt, sched, steps = _trainable(model, lr, steps)
    if NT is not None:
        hopt.add_param_group({"params": [tsb], "weight_decay": 0.0})

    def feats(px):
        f = pooled(model.get_image_features(pixel_values=px["pixel_values"].to(dev, dtype)))
        return F.normalize(f.float(), dim=-1)

    def prep(chunk):
        got = [(i, tix[t], k, im) for i, p, t, k in chunk if (im := prepare(p)) is not None]
        if len(got) < 2:
            return None
        return ([g[0] for g in got], [g[1] for g in got], np.array([g[2] for g in got]),
                proc(images=[g[3] for g in got], return_tensors="pt"))

    def batches():
        order, s = [], 0
        for step in range(steps):
            if s + bn > len(order):
                order, s = list(np.random.default_rng(step).permutation(len(noun))), 0
            yield ([noun[j] for j in order[s:s + bn]]
                   + caps[step * (batch - bn):(step + 1) * (batch - bn)])
            s += bn

    hS = torch.from_numpy(S[[k for *_, k in held]]).to(dev)

    def noun_bce():
        """Mean per-entry BCE on the held rows: content_distill's val BCE scale."""
        model.eval()
        Z = []
        with torch.no_grad():
            for got in tmap(prep, (held[s:s + 32] for s in range(0, len(held), 32)), workers):
                if got is not None:
                    Z.append((got[2], head(feats(got[3]))))
        model.train()
        pos = {k: j for j, (*_, k) in enumerate(held)}
        idx = torch.tensor([pos[k] for ks, _ in Z for k in ks], device=dev)
        return F.binary_cross_entropy_with_logits(torch.cat([z for _, z in Z]), hS[idx]).item()

    val = valset(db) if val_every else None
    best, bad, done = None, 0, 0
    ck = "content2-" if noun_text else "content"   # run 1's checkpoints stay readable
    if val:
        cap0, tag0 = validate(model, proc, tok, val)
        yield 0, steps, float("nan"), (cap0, tag0, noun_bce())
    CKPT.mkdir(parents=True, exist_ok=True)
    for got in tmap(prep, batches(), workers):
        if got is None:
            continue
        ids, ti, ks, px = got
        e = feats(px)
        n = len(e)
        logits = scale * e @ T[ti].to(dev).float().T + bias
        cap = -F.logsigmoid((2 * torch.eye(n, device=dev) - 1) * logits).sum() / n
        lab = ks >= 0
        nl = (F.binary_cross_entropy_with_logits(
            head(e[torch.from_numpy(lab).to(dev)]), torch.from_numpy(S[ks[lab]]).to(dev),
            reduction="sum") / max(lab.sum(), 1)) if lab.any() else e.new_zeros(())
        # equal weight on the first batch unless told otherwise: summed over
        # 2,000 nouns the BCE is ~20x a caption row's loss, and a fixed
        # weight guessed before seeing either would just pick the winner
        if noun_w is None and lab.any():
            noun_w = cap.item() / max(nl.item(), 1e-6)
            print(f"  noun weight {noun_w:.4f} (caption {cap.item():.3f} / noun {nl.item():.3f})",
                  flush=True)
        loss = cap + (noun_w or 0.0) * nl
        tl = e.new_zeros(())
        if NT is not None and lab.any():
            tl = F.binary_cross_entropy_with_logits(
                tsb[0].exp() * e[torch.from_numpy(lab).to(dev)] @ NT.T + tsb[1],
                torch.from_numpy(S[ks[lab]]).to(dev), reduction="sum") / lab.sum()
            if text_w is None:
                text_w = cap.item() / max(tl.item(), 1e-6)
                print(f"  noun-text weight {text_w:.4f} (noun-text {tl.item():.3f})", flush=True)
            loss = loss + text_w * tl
        keep = [j for j, i in enumerate(ids) if i in anchor]
        lv = e.new_zeros(())
        if drift and keep:
            bv = F.normalize(torch.tensor(np.array([anchor[ids[j]] for j in keep]), device=dev), dim=-1)
            lv = (1 - (e[keep] * bv).sum(-1)).mean()
            loss = loss + drift * lv
        loss.backward()
        opt.step()
        hopt.step()
        sched.step()
        opt.zero_grad(set_to_none=True)
        hopt.zero_grad(set_to_none=True)
        done += 1
        metrics = None
        if val_every and done % val_every == 0:
            c, t = validate(model, proc, tok, val)
            metrics = (c, t, noun_bce())
            model.save_pretrained(str(CKPT / f"{ck}{done}"))
            torch.save(lin.state_dict(), CKPT / f"{ck}{done}" / "head.pt")
            (CKPT / f"{ck}{done}" / "metric.json").write_text(json.dumps(
                {"step": done, "cap_auc": c, "tag_auc": t, "noun_bce": metrics[2]}))
            # tag AUC is a floor against the step-0 tower, not the best one:
            # the floor is "still knows what a sprite is", which is absolute
            if metrics[2] < (best[1] if best else 1e9) and t >= tag0 - 0.01:
                best, bad = (done, metrics[2]), 0
            elif (bad := bad + 1) >= patience:
                yield done, steps, loss.item(), metrics
                break
        yield done, steps, (cap.item(), nl.item(), lv.item(), tl.item()), metrics

    if best and best[0] != done:
        model = model.unload()
        model = PeftModel.from_pretrained(model, str(CKPT / f"{ck}{best[0]}"))
    model.merge_and_unload().save_pretrained(out)
    proc.save_pretrained(out)
    tok.save_pretrained(out)
    return out


# --- the text tower on nouns (entry 110) ----------------------------------------
# Two image-tower runs on the same labels were flat (§ 14fv), and a head on the
# stored vector only scores the nouns it was fit on: zero-shot, the one scorer
# that reaches a noun outside the vocabulary, reads the deck at 0.630 against
# the heads' 0.855. This run moves the *text* side toward qwen3-vl's P(yes) and
# leaves the image tower alone, so the 7.9M stored vectors stay valid - the
# image side of every pair is a table read, and a step is text forwards only.
NOUN_ADAPTER = STORE / "emb_pixel_nouns"
# content_heads' zero-shot prompt, so the gate's scorer is the one trained
NOUN_TEMPLATE = "pixel art of a {}"


def noun_split(V):
    """0 = test (never a noun target; the deck's open-vocabulary half), 1 =
    selection, 2 = train - by md5 of the noun, so the split survives a
    re-ordered vocabulary."""
    import hashlib
    d = [hashlib.md5(w.encode()).digest()[0] % 10 for w in V]
    return np.array([0 if x < 2 else 1 if x == 2 else 2 for x in d])


def train_nouns(db, nouns, vocab, steps=2000, rb=512, nb=256, cb=64, lr=1e-4, r=16,
                val_every=VAL_EVERY, patience=4, limit=None, image=None):
    """LoRA on the text tower, on noun P(yes) and captions. Yields progress.

    `image` = (registry name, load) puts that name's image tower in place of
    the stored vectors on both terms - entry 114's alternating step on
    `pixel_content2`. load(db, ids) -> (its model directory, {id: vector});
    a label row it lacks keeps its stored vector. The output and checkpoints
    are suffixed with the name, so 110's are not overwritten.

    * BCE of sigmoid(s*cos(stored image, text(template(noun))) + b) against
      P(yes), on rb train rows x nb train nouns a step; s and b trained, as in
      train_content's noun-text term.
    * SigLIP's sigmoid caption loss on cb caption rows against their stored
      vectors - the leash that keeps the tower a text encoder and not a
      2,000-word lookup table - weighted equal to the noun term on the first
      batch.

    Test nouns are never a noun target but do occur inside captions, as any
    word outside the vocabulary would in use. Selection is held-row BCE on the
    selection nouns, with tag AUC as a floor; never the deck.
    """
    import torch
    import torch.nn.functional as F
    from peft import LoraConfig, PeftModel, get_peft_model
    from transformers import AutoModel, AutoProcessor, AutoTokenizer

    from .embed import IMAGE_MODEL
    from .suspects import vectors

    z = np.load(nouns)
    S, X = z["S"], z["X"]
    X = X / np.linalg.norm(X, axis=1, keepdims=True)
    V = json.loads(Path(vocab).read_text())["wide"]
    assert len(V) == S.shape[1], f"{len(V)} nouns for {S.shape[1]} label columns"
    split = noun_split(V)
    tr, sel = np.flatnonzero(split == 2), np.flatnonzero(split == 1)
    cut = len(X) * 9 // 10     # content_distill's early-stopping slice
    steps = limit or steps
    _, caps, _ = content_rows(db, z["ids"])
    rng = np.random.default_rng(0)
    caps = [caps[i] for i in rng.permutation(len(caps))[:steps * cb]]
    if image:
        base, got = image[1](db, [int(i) for i in z["ids"]] + [i for i, *_ in caps])
        X = np.stack([got.get(int(i), x) for i, x in zip(z["ids"], X)])
        X = X / np.linalg.norm(X, axis=1, keepdims=True)
        cv = {i: got[i] for i, *_ in caps if i in got}
    else:
        cv = vectors(db, [i for i, *_ in caps])
    caps = [(cv[i], t) for i, _, t, _ in caps if i in cv]
    print(f"  {cut:,} train rows, {len(X) - cut:,} held; nouns {len(tr)} train,"
          f" {len(sel)} select, {(split == 0).sum()} test; {len(caps):,} caption rows", flush=True)

    out = NOUN_ADAPTER.with_name(NOUN_ADAPTER.name + (f"-{image[0]}" if image else "")
                                 + ("-smoke" if limit else ""))
    tag = f"-{image[0]}-" if image else ""
    if not image:
        base = str(ADAPTER) if ADAPTER.exists() else IMAGE_MODEL
    dev = util.device()
    model = AutoModel.from_pretrained(base, dtype=torch.bfloat16).to(dev)
    proc = AutoProcessor.from_pretrained(base)
    tok = AutoTokenizer.from_pretrained(base)
    scale, bias = model.logit_scale.exp().item(), model.logit_bias.item()
    prompts = tok([NOUN_TEMPLATE.format(w) for w in V], padding="max_length", max_length=64,
                  truncation=True, return_tensors="pt")["input_ids"].to(dev)
    Xg, Sg = torch.from_numpy(X).to(dev), torch.from_numpy(S).to(dev)

    def pooled(x):
        return x if torch.is_tensor(x) else x.pooler_output

    def text(ids):
        return F.normalize(pooled(model.get_text_features(input_ids=ids)).float(), dim=-1)

    def nouns_now():
        with torch.no_grad():
            return torch.cat([text(prompts[s:s + 256]) for s in range(0, len(V), 256)])

    # s and b warm-started on the frozen tower, or the first steps bend the
    # text vectors to absorb a scale two numbers could have taken
    model.eval()
    NT = nouns_now()
    tsb = torch.nn.Parameter(torch.tensor([math.log(scale), bias], device=dev))
    topt = torch.optim.Adam([tsb], lr=1e-2)
    for _ in range(300):
        b = torch.randint(0, cut, (4096,), device=dev)
        loss = F.binary_cross_entropy_with_logits(
            tsb[0].exp() * Xg[b] @ NT[tr].T + tsb[1], Sg[b][:, tr])
        topt.zero_grad()
        loss.backward()
        topt.step()
    print(f"  scale {tsb[0].exp().item():.1f} bias {tsb[1].item():.2f}, BCE {loss.item():.5f}",
          flush=True)

    def held_bce():
        was = model.training
        model.eval()
        NT = nouns_now()
        model.train(was)
        with torch.no_grad():
            z = tsb[0].exp() * Xg[cut:] @ NT.T + tsb[1]
            return tuple(F.binary_cross_entropy_with_logits(z[:, c], Sg[cut:][:, c]).item()
                         for c in (tr, sel))

    model = get_peft_model(model, LoraConfig(
        r=r, lora_alpha=2 * r, lora_dropout=0.05, bias="none",
        target_modules=r"text_model\..*\.(q_proj|k_proj|v_proj|out_proj)"))
    opt, sched, steps = _trainable(model, lr, steps)
    topt = torch.optim.Adam([tsb], lr=1e-3)

    val = valset(db) if val_every else None
    best, bad, done, cap_w = None, 0, 0, None
    if val:
        cap0, tag0 = validate(model, proc, tok, val)
        yield 0, steps, float("nan"), (cap0, tag0, *held_bce())
    CKPT.mkdir(parents=True, exist_ok=True)
    for step in range(steps):
        g = torch.Generator().manual_seed(step)
        rows = torch.randint(0, cut, (rb,), generator=g).to(dev)
        cols = torch.from_numpy(tr[torch.randperm(len(tr), generator=g)[:nb].numpy()]).to(dev)
        T = text(prompts[cols])
        nl = F.binary_cross_entropy_with_logits(
            tsb[0].exp() * Xg[rows] @ T.T + tsb[1], Sg[rows][:, cols])
        cb_rows = caps[step * cb:(step + 1) * cb]
        I = F.normalize(torch.tensor(np.array([v for v, _ in cb_rows]), device=dev).float(), dim=-1)
        C = text(tok([t for _, t in cb_rows], padding="max_length", max_length=64,
                     truncation=True, return_tensors="pt")["input_ids"].to(dev))
        n = len(I)
        logits = scale * I @ C.T + bias
        cap = -F.logsigmoid((2 * torch.eye(n, device=dev) - 1) * logits).sum() / n
        if cap_w is None:
            cap_w = nl.item() / max(cap.item(), 1e-6)
            print(f"  caption weight {cap_w:.5f} (noun {nl.item():.4f} / caption {cap.item():.3f})",
                  flush=True)
        loss = nl + cap_w * cap
        loss.backward()
        opt.step()
        topt.step()
        sched.step()
        opt.zero_grad(set_to_none=True)
        topt.zero_grad(set_to_none=True)
        done += 1
        metrics = None
        if val_every and done % val_every == 0:
            c, t = validate(model, proc, tok, val)
            metrics = (c, t, *held_bce())
            model.save_pretrained(str(CKPT / f"nouns{tag}{done}"))
            (CKPT / f"nouns{tag}{done}" / "metric.json").write_text(json.dumps(
                {"step": done, "cap_auc": c, "tag_auc": t, "train_bce": metrics[2],
                 "select_bce": metrics[3], "scale_bias": tsb.tolist()}))
            if metrics[3] < (best[1] if best else 1e9) and t >= tag0 - 0.01:
                best, bad = (done, metrics[3]), 0
            elif (bad := bad + 1) >= patience:
                yield done, steps, loss.item(), metrics
                break
        yield done, steps, (nl.item(), cap.item()), metrics

    if best and best[0] != done:
        model = model.unload()
        model = PeftModel.from_pretrained(model, str(CKPT / f"nouns{tag}{best[0]}"))
    model.merge_and_unload().save_pretrained(out)
    proc.save_pretrained(out)
    tok.save_pretrained(out)
    return out
