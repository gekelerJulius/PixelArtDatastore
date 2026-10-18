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
* **Not a per-image index lookup.** sqlite-vec's `MATCH ... AND k = 16` answered
  one image in 1.1s warm, 8.8 days over the 845k corpus of the time - worse than
  the problem. It is `dupes.topk_sim`'s streamed matmul per batch of queries.
"""
from difflib import SequenceMatcher

from . import dupes, pg
from .db import utcnow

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


# `flagged`'s HAVING as a per-row predicate, for the scheduler's pending query
# (pipeline.EXTRA, while `neighbours` was a stage). Without it the stage pended every aligned row - 2,091,811 on
# 2026-10-02, 1.48M of them with no align row at all - against a runner that
# takes only the flagged ones, so a drained tail read as "pending by its query,
# but ran 0 rows" every minute and the GPU lane never reached idle.
FLAGGED = "(SELECT max(a.cos) FROM align a WHERE a.image_id = i.id) < {gate}"


def flagged(db, limit=None):
    """Images whose every scored source is below align's gate.

    The population this exists for: max(cos) over the sources is what align
    ranks on, and below GATE a caption is more likely wrong than right.

    The stage's pending set is `neigh_at IS NULL` on the core; the gate itself
    stays a HAVING over `align`, because "every source below the cut" is a
    statement about a set of rows and not about one column.
    """
    from .align import GATE

    return [r[0] for r in db.execute(
        "SELECT a.image_id FROM align a JOIN images i ON i.id = a.image_id"
        f" WHERE {pg.pending('neighbours')} GROUP BY a.image_id, i.id"
        f" HAVING max(a.cos) < {GATE} ORDER BY "
        + dupes.last('a.image_id')
        + ", max(a.cos)"
        + (f" LIMIT {int(limit)}" if limit else ""))]


def topk(db, want, k=K, batch=4096, device=None):
    """{image_id: [(neighbour_id, cos), ...]} for every id in `want`.

    Through `dupes.topk_sim`, which streams the corpus past the card: this had
    its own `m[rows] @ m.T`, which needs the whole matrix resident - 14 GB at
    6.2M vectors, past the card, and 28 GB once the CPU fallback made it fp32.
    Self is excluded there by position, not assumed to be the top hit: a
    duplicate pair scores 1.0 too, and a sheet's cells are near-identical.
    The matrix stays in RAM unless `device` says otherwise, as in
    `suspects._iso`, and `batch` is large because each call streams it once.
    """
    # embed._norm already L2-normalises, so a dot product is the cosine. fp16
    # costs ~1e-3 of cosine, two orders below anything QUORUM turns on.
    ids, m = dupes.vectors(db, device=device or "cpu")
    pos = {int(v): n for n, v in enumerate(ids)}
    want = [i for i in want if i in pos]
    out = {}
    for s in range(0, len(want), batch):
        chunk = want[s:s + batch]
        cos, idx = dupes.topk_sim(m, [pos[i] for i in chunk], k)
        for i, cs, ix in zip(chunk, cos.tolist(), idx.tolist()):
            out[i] = [(int(ids[j]), c) for j, c in zip(ix, cs) if c >= FLOOR]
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

    from . import util
    from .attrs import PARALLEL, _attempt
    want = flagged(db, limit)
    if not want:
        return
    near = topk(db, want, k, device=device)
    per = texts(db, near)
    # the matmul's blocks have to be back on the card's free list before the first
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
        now = utcnow()
        db.execute(pg.CAPTION, (i, "neighbours", kw, now))
        # a new caption is a new source for `align` to score, so the stamp it
        # stamps comes off in the same transaction (see align.UNSCORED)
        db.execute("UPDATE images SET neigh_at=?, aligned_at=NULL WHERE id=?",
                   (now, i))
        db.commit()
        yield i, kw, None
