"""What the artists of the *nearest* images called them.

The ensemble's remaining failure is an image no source describes: florence2
invents a subject ("a red flower" for a moonlit silhouette), the tagger reaches
for the nearest anime prior ("pokemon (creature)" for a sword), and align scores
every source of the image below GATE. On 11,568 images nothing in the row is
right, and there is nothing left to reconcile.

But SigLIP2 places those images correctly even when no captioner describes
them. The tree-human hybrid's nearest neighbours are "Tree Golem animations",
"PixelDailies - Day 132: Ent", "The Dendron" and "Leshy" - four artists, four
independent titles, one subject. That is a source the image itself does not
carry, and it costs nothing to read: the vectors are already stored.

Two things this must not become:

* **Not a caption.** A neighbour describes a *different* picture. What survives
  is only what several unrelated artists said about several similar images, so
  the output is keywords, and a subject one neighbour alone names is dropped.
  QUORUM is what enforces that; without it this invents subjects exactly the
  way florence2 does, from better evidence.
* **Not a sqlite-vec scan.** `emb_image MATCH ... AND k = 16` answers one image
  in 1.1s warm, which is 8.8 days over this corpus - worse than the problem.
  The whole matrix is 845k x 1152, which is 1.9 GB in fp16 and fits on the card
  with room to spare, so it is one matmul per batch of queries instead.
"""
from difflib import SequenceMatcher

import numpy as np

from . import dupes

# Neighbours to look at, and how many of them must independently support a
# keyword before it is kept. 16/3 on the four images that prompted this: the
# tree hybrid has 5 supporting titles inside 16, the toilet-paper sprite 4, and
# the moonlit silhouette 1 - which is the case that must produce nothing rather
# than "cave".
K = 16
QUORUM = 3

# Neighbours are ranked, never radius-filtered. The tree hybrid's nearest
# usable neighbour sits at cosine distance 0.77 and the toilet paper's at 0.37;
# one radius cannot admit the first without admitting garbage for the second.
# This is only a floor against an image whose neighbours are unrelated - the
# 16th neighbour of a one-off is nobody's idea of similar.
FLOOR = 0.15

# What counts as a human-written description of a neighbour, best first.
# artist_text is the distilled post (attrs.focus), `dataset` is a corpus that
# shipped its own captions; a raw title is the fallback and is often noise
# ("Am I improving?"), which is what QUORUM is for.
NEIGHBOUR_TEXT = """SELECT i.id, COALESCE(
    NULLIF(s.artist_text, ''),
    (SELECT c.text FROM captions c WHERE c.image_id = i.id AND c.model = 'dataset'),
    NULLIF(s.meta->>'title', ''),
    NULLIF(s.meta->>'alt', ''))
  FROM images i LEFT JOIN image_side s ON s.image_id = i.id
  WHERE i.id = ANY(?)"""


def flagged(db, limit=None):
    """Images whose every scored source is below align's gate.

    The population this exists for: max(cos) over the sources is what align
    ranks on, and below GATE a caption is more likely wrong than right.

    The stage's pending set is `neigh_at IS NULL` on the core; the gate itself
    stays a HAVING over `align`, because "every source below the cut" is a
    statement about a set of rows and not about one column.
    """
    from . import pg
    from .align import GATE

    return [r[0] for r in db.execute(
        "SELECT a.image_id FROM align a JOIN images i ON i.id = a.image_id"
        f" WHERE {pg.pending('neighbours')} GROUP BY a.image_id, i.id"
        f" HAVING max(a.cos) < {GATE} ORDER BY "
        + dupes.last('a.image_id')
        + ", max(a.cos)"
        + (f" LIMIT {int(limit)}" if limit else ""))]


def matrix(db, device=None):
    """(ids, NxD tensor) of every stored image vector, on the best device.

    `dupes.vectors` is the identical load and already honours PAD_DEVICE and
    falls back to the CPU when a caption job has the card; this had its own copy
    pinned to "cuda", which is why `verify.neighbour` could not be scored beside
    a running pipeline. `device` overrides (the offline tests pin "cpu").

    embed._norm already L2-normalises, so a dot product is the cosine and no
    renormalising is needed here. fp16 halves both the transfer and the matmul
    and costs ~1e-3 of cosine, which is two orders below anything QUORUM turns on.
    """
    from .dupes import vectors
    return vectors(db, device=device)


def topk(db, want, k=K, batch=512, device=None):
    """{image_id: [(neighbour_id, cos), ...]} for every id in `want`.

    One (batch x 694k) matmul per batch. The self-match is dropped rather than
    assumed to be row 0: a duplicate pair scores 1.0 too, and a sheet's cells
    are near-identical.
    """
    import torch
    ids, m = matrix(db, device)
    # x86 has no fp16 gemm worth the name - the same matmul is 40x slower in
    # half than in float on the E-cores - and 845k x 1152 fp32 is 3.9GB, which
    # is affordable off the card and is not on it.
    if m.device.type == "cpu":
        m = m.float()
    dev = m.device
    pos = {int(v): n for n, v in enumerate(ids)}
    want = [i for i in want if i in pos]
    out = {}
    for s in range(0, len(want), batch):
        chunk = want[s:s + batch]
        rows = torch.tensor([pos[i] for i in chunk], device=dev)
        sim = m[rows] @ m.T
        sim[torch.arange(len(chunk), device=dev), rows] = -1
        # never more neighbours than there are images, the way dupes.semantic
        # caps it: 16 is right for a corpus and raises on a store of four.
        cos, idx = sim.topk(min(k, sim.shape[1]), dim=1)
        for i, (cs, ix) in enumerate(zip(cos.tolist(), idx.tolist())):
            out[chunk[i]] = [(int(ids[j]), c) for j, c in zip(ix, cs) if c >= FLOOR]
    return out


def texts(db, neighbours):
    """{image_id: [text, ...]} - the human-written text of each image's
    neighbours, deduplicated.

    Duplicated on purpose only where the artists are different: a sheet split
    into cells gives 16 neighbours carrying one post's words, and counting that
    as 16 votes would hand QUORUM to a single artist. Identical strings collapse
    to one vote for exactly that reason.
    """
    ids = sorted({n for ns in neighbours.values() for n, _ in ns})
    if not ids:
        return {}
    # one array parameter, not 900-id chunks: the chunking was sqlite's
    # variable limit and Postgres has no equivalent - an array is one binding.
    have = {r[0]: r[1] for r in db.execute(NEIGHBOUR_TEXT, (ids,)) if r[1]}
    return {i: _independent(have[n] for n, _ in ns
                            if n in have and have[n].strip())
            for i, ns in neighbours.items()}


# Two neighbour texts this similar are one pack, not two witnesses. Dropping the
# repeat is what QUORUM already means - it counts sources that agree
# independently, and five sprites from one sheet titled "... animal 095",
# "... animal 096" were voting five times. It also keeps the prompt out of the
# shape that aborts llama.cpp: two near-identical long lines in one prompt
# crash it outright, and a single digit of difference is not enough to save it
# (docs/measured/throughput.md § 7).
SAME = 0.9


def _independent(texts):
    """Neighbour texts with the near-duplicates of earlier ones dropped."""
    kept = []
    for t in texts:
        t = t.strip()
        if not any(SequenceMatcher(None, t, k).ratio() > SAME for k in kept):
            kept.append(t)
    return kept


PROMPT = """Below are the titles and descriptions their own artists gave to
{n} pixel art images that a vision model places right next to one image we
cannot identify. They are different pictures, not this one.

Name only what several of them independently agree on. If at least {quorum} of
them point at the same subject, creature, object or setting, answer with two to
six lowercase keywords for it. If they do not agree - if they are generic
("nice work", "any feedback?"), or each names something different - answer with
exactly NONE. Never answer from a single one of them.

{texts}

Answer with the keywords on one line, or NONE. No preamble."""


def keywords(texts_for_one, quorum=QUORUM, model=None):
    """The keywords a quorum of neighbours agree on, or "" if they do not."""
    from .attrs import MODEL, ask
    if len(texts_for_one) < quorum:
        return ""
    numbered = "\n".join(f"{i}. {t.strip()[:300]}"
                         for i, t in enumerate(texts_for_one, 1))
    out = ask(PROMPT.format(n=len(texts_for_one), quorum=quorum, texts=numbered),
              model or MODEL, schema=None, max_tokens=60).strip()
    return "" if out.upper().startswith("NONE") else out


def run(db, limit=None, k=K, quorum=QUORUM, workers=None, device=None):
    """Write a `neighbours` caption for each align-flagged image. Resumable.

    Yields (image_id, keywords, error). "" is an answer - the neighbours did not
    agree - and is stored, so the row leaves the pending set exactly the way
    attrs.focus's "" does.
    """
    import time

    from . import util
    from .attrs import PARALLEL, _attempt
    want = flagged(db, limit)
    if not want:
        return
    near = topk(db, want, k, device=device)
    per = texts(db, near)
    # the matmul's 1.9GB has to be back on the card's free list before the first
    # ask(): llama-server needs the card to itself at -ngl 99, and
    # every row comes back 500 "upstream command exited prematurely" if it is not.
    from . import embed
    embed.free_vram()
    # every flagged image, not only the ones that got neighbour texts: an image
    # whose neighbours are all untitled (or which has no vector left, because it
    # was retired out from under its align rows) yields no text, and skipping it
    # leaves it in this stage's pending set forever. "no neighbour said
    # anything" is the same answer as "they did not agree", and is stored the
    # same way. keywords() returns "" below quorum without asking the model.
    ids = list(want)
    ask = _attempt(lambda i: keywords(per.get(i, ()), quorum))
    for i, (kw, err) in zip(ids, util.tmap(ask, ids, workers or PARALLEL)):
        if err is not None:
            yield i, None, err
            continue
        import datetime
        now = datetime.datetime.now(datetime.UTC)
        db.execute("INSERT INTO captions (image_id, model, text, created_at)"
                   " VALUES (?,'neighbours',?,?) ON CONFLICT (image_id, model)"
                   " DO UPDATE SET text=EXCLUDED.text,"
                   " created_at=EXCLUDED.created_at", (i, kw, now))
        # a new caption is a new source for `align` to score, so the stamp it
        # stamps comes off in the same transaction (see align.UNSCORED)
        db.execute("UPDATE images SET neigh_at=?, aligned_at=NULL WHERE id=?",
                   (now, i))
        db.commit()
        yield i, kw, None
