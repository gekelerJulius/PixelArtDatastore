"""Embeddings: SigLIP2 for pixels, Qwen3-Embedding for descriptions.

Models load lazily and one at a time — 12GB of VRAM is not enough to keep a
VLM and both embedders resident.
"""
import collections
import functools
import itertools
import os
import threading

import numpy as np
import torch

from . import dupes, ingest, util
from .db import STORE, utcnow
from .util import tmap

# name -> (repo, dim). The key is also the vector table's suffix, so adding a
# model here is all it takes to store a second opinion alongside the first.
# `siglip2` is every vector the corpus has stored: changing its repo invalidates
# them silently, so benchmark a challenger under a new name instead.
# dtype is per-model on purpose: DINOv3-L overflows in float16 and returns a
# tensor of NaN, silently - it is fp32-trained with activations outside fp16's
# range. bfloat16 has fp32's exponent, so it costs nothing and does not.
# siglip2 stays float16 against the bf16 default because that is what wrote
# `emb_image`: bf16 is the same speed (63.9 against 63.3 img/s) and -0.0060
# [-0.0111, -0.0010] family top-1 against the stored vectors (§ 14il).
IMAGE_MODELS = {
    "siglip2":  ("google/siglip2-so400m-patch14-384", 1152, torch.float16),
    "naflex":   ("google/siglip2-so400m-patch16-naflex", 1152, torch.float16),
    "dinov3":   ("facebook/dinov3-vitl16-pretrain-lvd1689m", 1024, torch.bfloat16),
    "dinov2":   ("facebook/dinov2-large", 1024, torch.bfloat16),
    # siglip2 with pad/finetune.py's LoRA merged in, so this needs no branch
    # here and none in bench: it is a local directory AutoModel can open. Only
    # exists once `pad finetune` has run.
    "pixel":    (str(STORE / "emb_pixel"), 1152, torch.float16),
    # ...and the image tower's run, under its own name. `pixel` is
    # --freeze-image, so its vision weights are bit-identical to siglip2 and
    # benching it against them scores the same vectors twice (§ 14ax); this one
    # moves them, which is why it may never be written to `pixel` and why the
    # bench can see it at all.
    "pixel_img": (str(STORE / "emb_pixel_img"), 1152, torch.float16),
    # ...and the image tower adapted on captions and noun P(yes) (entry 101),
    # under its own name for the same reason.
    "pixel_content": (str(STORE / "emb_pixel_content"), 1152, torch.float16),
    # ...and with the nouns also trained through the frozen text tower
    "pixel_content2": (str(STORE / "emb_pixel_content2"), 1152, torch.float16),
    # ...and `pixel` with its *text* tower tuned on noun P(yes) (entry 110); the
    # image tower is bit-identical to siglip2, so it reads the stored vectors
    "pixel_nouns": (str(STORE / "emb_pixel_nouns"), 1152, torch.float16),
    # A VLM embedder, not a dual tower: it answers on .embedding() after a chat
    # template, which is what ADAPTERS below exists for. 2048d, Matryoshka to
    # 256d, and a 2B decoder to run per image - so the bench decides it long
    # before a corpus pass is priced.
    "wemm":     ("tencent/WeMM-Embedding-2B", 2048, torch.bfloat16),
}
IMAGE_MODEL = IMAGE_MODELS["siglip2"][0]
TEXT_MODEL = "Qwen/Qwen3-Embedding-0.6B"
# PAD_DEVICE=cpu runs a bench on the E-cores while the card is busy: the
# llama-swap models are taskset to the 8 P-cores, so cores 8-19 are free and
# a challenger can be scored without stopping the pipeline for it.
DEVICE = util.device(fallback=False)
_loaded = {}


def _load(kind):
    from transformers import AutoModel, AutoProcessor, AutoTokenizer

    if kind in _loaded:
        return _loaded[kind]
    _loaded.clear()  # only one model in VRAM at a time
    torch.cuda.empty_cache()
    # float16 on CPU is unimplemented for half the ops torch needs here and
    # glacial for the rest, so the per-model dtype above is a CUDA choice only.
    cast = (lambda d: torch.float32) if DEVICE == "cpu" else (lambda d: d)
    if kind in IMAGE_MODELS:
        repo, _, dtype = IMAGE_MODELS[kind]
        # trust_remote_code is for the challengers only in practice: none of
        # the incumbents ships an auto_map, so it changes nothing for them.
        m = AutoModel.from_pretrained(repo, dtype=cast(dtype),
                                      trust_remote_code=True).to(DEVICE).eval()
        _loaded[kind] = (m, AutoProcessor.from_pretrained(repo, trust_remote_code=True))
    else:
        m = AutoModel.from_pretrained(TEXT_MODEL, dtype=cast(torch.float16)).to(DEVICE).eval()
        _loaded[kind] = (m, AutoTokenizer.from_pretrained(TEXT_MODEL, padding_side="left"))
    return _loaded[kind]


def free_vram():
    """Drop our own torch weights before handing the card to llama.cpp.

    The caching allocator returns to the pool on empty_cache(), but the loaded
    model itself does not: embed-text left 3.9GB of Qwen3-Embedding resident,
    llama-server needs the card to itself for the LLM stages' model at -ngl 99
    (`qwen-daily` then, `qwen3-vl` since § 14g), and every focus row came back
    500 "upstream command exited prematurely" for two hours.

    Here and not in pipeline.py, where it was: `neighbors.run` has to call it
    between its own matmul and the first `ask()`, and a stage module importing
    the scheduler is the one edge in the module graph that points backwards
    (docs/architecture.md § 2). It is the weights this module loads.
    """
    import gc

    from . import caption
    caption._loaded.clear()
    _loaded.clear()
    gc.collect()
    torch.cuda.empty_cache()


def _norm(x):
    x = getattr(x, "pooler_output", x)  # transformers 5 wraps features in an output object
    return (x / x.norm(dim=-1, keepdim=True)).float().cpu().numpy()


def _open(p):
    """A sprite is upscaled nearest-neighbour before the processor ever sees it.

    Handing a 16x16 sprite straight to a 384px encoder means a 24x bicubic
    upsample: every hard edge - the whole drawing, at this size - becomes a
    gradient. caption.prepare already solves this for the VLMs; the embedders
    had been reading the blurred version all along.

    The processor's own last resize to 384x384 stays BILINEAR on purpose: a
    per-axis integer NEAREST + BOX input is the textbook pixel-art answer and
    measured -0.010 top-1 on proved families, and compositing alpha was
    neutral (docs/measured/embedder.md § 14eo).
    """
    from .caption import prepare
    return prepare(p)


def _default_prep(proc, images):
    return proc(images=images, return_tensors="pt")


def _default_forward(model, px):
    # CLIP-family models expose a projection head; DINO has none, and its
    # pooled CLS token is the feature everyone uses.
    return (model.get_image_features(**px) if hasattr(model, "get_image_features")
            else model(**px).pooler_output)


def _vlm_prep(proc, images):
    """One image per chat turn and no text at all - how a VLM embedder is asked
    for a plain image vector (WeMM's card: use any subset of the content items).
    """
    text = [proc.apply_chat_template(
        [{"role": "user", "content": [{"type": "image", "image": im}]}],
        tokenize=False, add_generation_prompt=False) for im in images]
    # padding, because a VLM embedder's token count follows the image's aspect
    # ratio: a batch of one sprite size works without it and the asset set,
    # which is 16px to 32px and both orientations, does not. Right, not left:
    # WeMM pools at `attention_mask.sum(1) - 1`, so a left-padded batch would
    # read a pad token as the sentence's end and vectorise the padding.
    return proc(text=text, images=list(images), padding=True,
                padding_side="right", return_tensors="pt")


def _vlm_forward(model, px):
    return model.embedding(**px)


# name -> (prep, forward), for a challenger whose vector does not come out of a
# dual tower's `get_image_features`. Two functions rather than a branch in
# image_batches, so a VLM embedder still runs under the same threaded prefetch
# every rate in docs/measured/README.md was measured with.
ADAPTERS = {"wemm": (_vlm_prep, _vlm_forward)}


@torch.inference_mode()
def image_batches(paths, batch=32, workers=8, model_name="siglip2"):
    """Yields (paths, L2-normalised vectors) a batch at a time.

    Decoding and preprocessing are two thirds of this stage - measured at 0.71s
    decode + 1.66s preprocess against 1.07s on the GPU for 64 images - and they
    ran on the same thread as the forward pass, so the card sat idle for both.
    Threads prepare the next batches while the GPU works on this one; PIL and
    the processor's numpy both release the GIL, so they actually overlap.

    8 threads, not 4: over 1,500 live images with the pipeline stopped, 4 is
    47.1 img/s and 8 is 60.1, with 12 (60.0) and 16 (59.6) flat - so 4 threads
    were the ceiling on this stage, not the card (2026-09-16, § 14dr).
    """
    model, proc = _load(model_name)
    make, forward = ADAPTERS.get(model_name, (_default_prep, _default_forward))

    def prep(chunk):
        # errors come back as a missing path, not an exception: this stage gates
        # every stage below it, so one unreadable file out of 600k must not take
        # its batch - and with it the pipeline - down.
        got = [(p, im) for p, im in ((p, _open(p)) for p in chunk) if im]
        if not got:
            return [], None
        return ([p for p, _ in got], make(proc, [im for _, im in got]))

    chunks = (paths[i:i + batch] for i in range(0, len(paths), batch))
    # ahead=1, so the prefetch holds `workers` batches and not `workers * 2`:
    # `prepare` allows 2048x2048, i.e. 12.6 MB an image, so at 8 threads the
    # default queued 512 decoded images - GBs of the parent's anon, for a queue
    # the card empties one batch at a time.
    if model_name in ADAPTERS or DEVICE == "cpu":
        ready = tmap(prep, chunks, workers, ahead=1)
    else:
        ready = _prepped(chunks, IMAGE_MODELS[model_name][0])
    for chunk, px in ready:
        if px is None:
            continue
        if isinstance(px, tuple):               # from _prepped
            px = {"pixel_values": torch.from_numpy(_take(px)).to(DEVICE, model.dtype)}
        else:
            px = px.to(DEVICE, model.dtype)
        yield chunk, _norm(forward(model, px))


# Processes, not threads, for the default processor. The threads above share
# the pipeline parent's GIL with three other lanes' Python, and SigLIP's image
# processor is PIL and numpy at 50ms an image: standalone this stage is 60
# img/s, inside the pipeline it made ~12 with the card at 9% - and being first
# on the GPU lane, it held the captioners at zero for as long as clean fed it
# (2026-09-23). Same processor, same float32 out, so the vectors are the ones
# the threads made. Normal priority, unlike the clean pool: the card waits on
# these. ponytail: spawned once per process and never shrunk; 6 workers each
# hold transformers and torch (~0.5 GB).
PREP_WORKERS = int(os.environ.get("PAD_EMBED_PREP", 6))
_prep_pool = []


def _prep_job(args):
    """Pool worker: (paths that decoded, pixel_values as float32 numpy)."""
    chunk, repo = args
    if repo not in _procs:
        from transformers import AutoProcessor
        _procs[repo] = AutoProcessor.from_pretrained(repo, trust_remote_code=True)
    got = [(p, im) for p, im in ((p, _open(p)) for p in chunk) if im]
    if not got:
        return [], None
    px = _procs[repo](images=[im for _, im in got], return_tensors="np")["pixel_values"]
    # through tmpfs, not the result pipe: 56 MB a batch arrives in 64 KB reads
    # that each re-take the parent's GIL, and beside one busy Python thread
    # that was 1.44s a batch against 0.07s this way - in the pipeline, 13
    # img/s with these workers idle at 7% and the card at 4% (2026-09-23).
    out = f"{SHM}{os.getpid()}-{next(_seq)}"
    px.tofile(out)
    return [p for p, _ in got], (out, px.shape)


_procs = {}
_seq = itertools.count()
SHM = "/dev/shm/pad-embed-"


def _take(handoff):
    """The batch a worker left in tmpfs, read once and removed."""
    out, shape = handoff
    try:
        return np.fromfile(out, np.float32).reshape(shape)
    finally:
        os.unlink(out)


def _prep_init():
    """One thread per worker. Each spawned worker imports torch, which starts a
    pool per core, so six of them were 120 threads on 20 cores: 14.9 img/s
    prep-only against 89.3 with this, beside a running pipeline (2026-09-23)."""
    from threadpoolctl import threadpool_limits
    torch.set_num_threads(1)
    threadpool_limits(1)


def _prepped(chunks, repo):
    """`_prep_job` over the chunks, in order, PREP_WORKERS batches ahead."""
    from collections import deque
    if not _prep_pool:
        import glob
        import multiprocessing
        # a parent killed mid-chunk leaves its unread batches behind
        for f in glob.glob(f"{SHM}*"):
            os.unlink(f)
        from concurrent.futures import ProcessPoolExecutor
        _prep_pool.append(ProcessPoolExecutor(
            PREP_WORKERS, mp_context=multiprocessing.get_context("spawn"),
            initializer=_prep_init))
    ex, futs = _prep_pool[0], deque()
    try:
        for c in chunks:
            futs.append(ex.submit(_prep_job, (c, repo)))
            if len(futs) >= PREP_WORKERS:
                yield futs.popleft().result()
        while futs:
            yield futs.popleft().result()
    finally:
        # a consumer that stops early (a failed `store`) still owns what is in
        # flight, and the pool outlives it - 56 MB of tmpfs a batch otherwise
        for f in futs:
            try:
                if (r := f.result())[1] is not None:
                    os.unlink(r[1][0])
            except Exception:
                pass


def images(paths, batch=32, model_name="siglip2"):
    """L2-normalised image vectors, so cosine similarity is a plain dot product."""
    out = [v for _, v in image_batches(paths, batch, model_name=model_name)]
    return np.vstack(out) if out else np.empty((0, 0), np.float32)


@torch.inference_mode()
def texts(strings, batch=16):
    """Last-token pooling, as Qwen3-Embedding expects.

    Batched by length. Every sequence in a batch is padded to the longest one in
    it, so a 20-token caption sharing a batch with a 512-token one costs the
    same as the 512-token one; sorting puts similar lengths together and the
    padding largely disappears. The caller's order is restored before returning.
    """
    model, tok = _load("text")
    order = sorted(range(len(strings)), key=lambda i: len(strings[i]))
    out = [None] * len(strings)
    for i in range(0, len(order), batch):
        idx = order[i:i + batch]
        b = tok([strings[j] for j in idx], padding=True, truncation=True,
                max_length=512, return_tensors="pt").to(DEVICE)
        h = model(**b).last_hidden_state[:, -1]  # left-padded, so -1 is the last real token
        for j, v in zip(idx, _norm(h)):
            out[j] = v
    return np.vstack(out) if out else np.empty((0, 0), np.float32)


# Which core timestamp a vector table stamps. The stage's pending set is that
# column being NULL, and it is written in the same statement as the vector, so
# there is no second site to miss (pg.py, redesign § 5).
STAMP = {"emb_image": "embedded_at", "emb_text": "text_at"}


def store(db, table, ids, vecs, replace=False):
    """Write one vector per id, and stamp the stage column in the same statement.

    `replace` is vestigial and kept only so callers read the same: an upsert
    overwrites either way. It used to matter because `INSERT OR REPLACE` did
    not work on a vec0 table at all - sqlite-vec v0.1.9 raised "UNIQUE
    constraint failed" rather than replacing - so entry 22's re-embed needed a
    separate `UPDATE ... SET embedding` path to keep every row holding a valid
    vector at every moment. ON CONFLICT is that property for free.
    """
    from pgvector import HalfVector

    rows = [(int(i), HalfVector(v.astype(np.float16)), utcnow())
            for i, v in zip(ids, vecs)]
    db.executemany(
        f"INSERT INTO {table} (image_id, v, at) VALUES (?, ?, ?)"
        " ON CONFLICT (image_id) DO UPDATE SET v = EXCLUDED.v, at = EXCLUDED.at",
        rows)
    if stamp := STAMP.get(table):
        db.executemany(f"UPDATE images SET {stamp} = ? WHERE id = ?",
                       [(at, i) for i, _, at in rows])
    db.commit()


# `store` off the GPU thread and over several connections. Each insert updates
# `emb_image`'s HNSW graph - 20 GB over 8.7M vectors, mostly not in
# shared_buffers - at 9ms warm and 131ms cold (871 of 1,411 pages read), so
# one connection was 26-91 inserts/s and the lane made 13-25 img/s with the
# card at 4%. The work is IO waits, and 16 connections sustained 405/s
# (2026-09-23). ponytail: one connection per writer thread, never closed.
WRITERS = 8
_pool = []
_local = threading.local()


def _writers():
    if not _pool:
        from concurrent.futures import ThreadPoolExecutor
        _pool.append(ThreadPoolExecutor(WRITERS, thread_name_prefix="emb-store"))
    return _pool[0]


def _store_here(dsn, table, ids, vecs):
    """`store` on this writer's own connection to the caller's database.

    A connection that sat idle between chunks can be gone (a server restart,
    or the test harness terminating its backends), so a lost connection is
    reopened and the batch written once more; anything else is the caller's.
    """
    import psycopg

    from .db import connect
    for attempt in (0, 1):
        if getattr(_local, "dsn", None) != dsn:
            _local.db, _local.dsn = connect(dsn), dsn
        try:
            return store(_local.db, table, ids, vecs)
        except Exception as e:
            try:
                _local.db.close()
            except Exception:
                pass
            _local.dsn = None
            if attempt or not isinstance(e, psycopg.OperationalError):
                raise




def table_of(model_name):
    # the corpus's first vector set predates the registry and is still named
    # emb_image; every later model gets emb_<name>.
    return "emb_image" if model_name == "siglip2" else f"emb_{model_name}"


def forget(db, image_id):
    """Drop every image vector for one image, whichever models have seen it.

    One caller: `clean` dropping a *live* image's vector so a re-cleaned file
    re-embeds. `ingest.retire` used to call it too and had to copy the vector
    into `emb_retired` first, because a retired image is the only place a
    reject classifier's positive class comes from - a retired row keeps its
    vector now, so neither the copy nor the table exists.

    The stamp goes with the vector: they are one statement in `store` and they
    have to be one here, or the row has no vector and never pends for another.
    """
    for name in IMAGE_MODELS:
        tbl = table_of(name)
        if db.execute("SELECT to_regclass(?)", (tbl,)).fetchone()[0] is None:
            continue
        db.execute(f"DELETE FROM {tbl} WHERE image_id=?", (image_id,))
        if stamp := STAMP.get(tbl):
            db.execute(f"UPDATE images SET {stamp}=NULL WHERE id=?", (image_id,))


def run_images(db, batch=32, limit=None, where="true", model_name="siglip2",
               redo=None):
    """Embed every image without a vector yet. Resumable; yields (done, total, last_id).

    `redo` re-embeds rows that already have a vector, which is what entry 22
    needs: 37.5% of `emb_image` was written before `_open`'s nearest-neighbour
    upscale existed, pending is "has no stamp", so nothing would ever revisit
    them (docs/measured/embedder.md § 14l). **Nothing is deleted for it.** `store` upserts,
    so the row is overwritten in place - the only thing the
    old `DELETE FROM emb_image` bought was making the rows pend, at the cost of
    leaving `dupes`, `notpix`, `align`, `neighbours` and `pad search` blind for
    the 3.8 hours of the pass (§ 14v).

    It is an **id watermark, not a bool**, for the same reason `caption.run`'s
    `redo` is an epoch cutoff: "already done" cannot be "has a row" during a
    re-run, so a 3.8h pass needs some other way to resume. Rows go in `id`
    order and `store` commits per batch, so restarting with the last id this
    yielded picks up exactly where it stopped. `redo=0` is the whole corpus.
    """
    from . import pg

    tbl = table_of(model_name)
    # The anti-join is gone: the pending set is a predicate over `images`
    # alone with a partial index over exactly it (redesign § 5). Under the old
    # store this clause was `NOT IN (SELECT image_id FROM emb_image)` and
    # 0.57s a call - and the correlated form nobody was allowed to write was
    # 10.0s, because sqlite-vec answered each question by walking its chunks.
    pend = f"id > {int(redo)}" if redo is not None else pg.PENDING["embed-image"]
    # suspected duplicates last (TODO entry 16) - but not under `redo`, whose
    # resume point is the highest id committed and is only safe in pure id
    # order. A re-run replaces vectors that exist, so it pends nothing anyway.
    head = "SELECT i.id, COALESCE(i.clean_path, i.path) path FROM images i"
    cond = f"({where}) AND {pg.LIVE} AND {pend}"
    rows = db.execute(
        f"{head} WHERE {cond} ORDER BY id"
        + (f" LIMIT {int(limit)}" if limit else "") if redo is not None
        else dupes.first(head, cond, limit)).fetchall()
    # one prefetching pass over the whole chunk, not a fresh one per batch:
    # restarting it every 32 images gave the prefetch nothing to run ahead of
    by_path = {r["path"]: r["id"] for r in rows}
    got, done, last = set(), 0, redo
    inflight = collections.deque()

    def settle():
        nonlocal done, last
        fut, paths, ids = inflight.popleft()
        fut.result()
        got.update(paths)
        done += len(paths)
        # popped in submission order, so this batch and every one before it
        # are committed: its highest id is a safe resume point.
        last = max(ids) if last is None else max(last, *ids)
        return done, len(rows), last

    for paths, vecs in image_batches([r["path"] for r in rows], batch,
                                     model_name=model_name):
        ids = [by_path[p] for p in paths]
        inflight.append((_writers().submit(_store_here, db.pg.info.dsn, tbl, ids, vecs), paths, ids))
        while len(inflight) > WRITERS or (inflight and inflight[0][0].done()):
            yield settle()
    while inflight:
        yield settle()
    # anything that never came back could not be decoded. Deal with it here, or
    # it is pending again next chunk - forever, at the head of the same query.
    #
    # Not during a `redo`: a row being re-embedded already has a vector, so it
    # is in nobody's pending set and cannot starve the stages below it - which
    # is the entire reason this call exists (see ingest.unusable). Applying it
    # here would let one transient decode failure delete the clean file of a
    # row that was perfectly fine, or retire it, 845,414 times over.
    if redo is None:
        for path, id_ in by_path.items():
            if path not in got:
                ingest.unusable(db, id_, "cannot decode")


def run_texts(db, batch=16, limit=None, where="true"):
    """Embed one description per image: the reconciled caption if attrs has
    written one, otherwise every captioner's text concatenated."""
    from . import pg

    # the reconciled `merged` caption wins outright where attrs has produced
    # one: concatenating it with the raw captions would put the very
    # hallucinations it resolved back into the vector.
    #
    # Driven from `images` and not from `captions`: the pending set is a
    # predicate on the core (`text_at IS NULL` and some captioner has run) with
    # a partial index over it, where it used to be a GROUP BY anti-join over
    # 2.7M caption rows - one of the scan class this redesign is about.
    rows = db.execute(dupes.first(
        "SELECT i.id, COALESCE(max(c.text) FILTER (WHERE c.model = 'merged'),"
        " string_agg(c.text, ' ')) t FROM images i JOIN captions c"
        " ON c.image_id = i.id",
        f"({where}) AND {pg.LIVE} AND {pg.PENDING['embed-text']}", limit,
        group=" GROUP BY i.id")).fetchall()
    for i in range(0, len(rows), batch):
        chunk = rows[i:i + batch]
        store(db, "emb_text", [r[0] for r in chunk], texts([r[1] for r in chunk], batch))
        yield i + len(chunk), len(rows)


@functools.lru_cache(maxsize=4)
def _text_tokenizer(model_name):
    # from_pretrained is ~120ms and align.run calls query_text once per batch
    # of 2048 images, forever. It cannot change under a live process.
    from transformers import AutoTokenizer
    return AutoTokenizer.from_pretrained(IMAGE_MODELS[model_name][0])


# One forward, whatever the caller asks for, was a 12GB ceiling every caller had
# to know about: `align --batch` counts *images*, and once the re-tag gave every
# image a distinct tagger phrase that was ~2.3 phrases each - 4.7k in one call,
# OOM at "tried to allocate 2.73 GiB". finetune.py already carried its own loop
# for the same reason. Bound it here instead, so --batch stays a memory-free
# choice. 1024 x 64 tokens is ~1.3 GiB of activation.
TEXT_BATCH = 1024


@torch.inference_mode()
def query_text(strings, model_name="siglip2"):
    """Encode text with the image model's *text* tower — same space as its image
    vectors, so a phrase can be matched against images that were never
    captioned."""
    model, _ = _load(model_name)
    tok = _text_tokenizer(model_name)
    out = []
    for i in range(0, len(strings), TEXT_BATCH):
        b = tok(strings[i:i + TEXT_BATCH], padding="max_length", max_length=64,
                truncation=True, return_tensors="pt").to(DEVICE)
        out.append(_norm(model.get_text_features(**b)))
    return np.vstack(out) if out else np.empty((0, 0), np.float32)


def search(db, query, k=10, table="emb_image"):
    name = table.removeprefix("emb_")
    # `pixel_nouns`' image tower is siglip2's, so its text tower reads the stored
    # `emb_image` vectors: recall@10 +0.045 [+0.032, +0.059] on whole captions,
    # +0.026 [+0.014, +0.038] on a typed noun phrase (docs/measured/embedder.md
    # § 14gh). The other query_text callers keep siglip2; their cuts were fit on it.
    name = "pixel_nouns" if name == "image" else name
    from pgvector import HalfVector

    vecs = texts([query]) if table == "emb_text" else query_text([query], name)
    q = HalfVector(vecs[0].astype(np.float16))
    # `<=>` is cosine distance and the HNSW index is built for exactly it. The
    # ef_search that makes the answer the one it claims to be is set in
    # `db.connect`; see probes/hnsw_recall.py for why the default is not it.
    #
    # Live images only, filtered inside the walk: a retired row keeps its
    # vector, and 1,650 of the nearest 2,000 to "robot" were retired. As a
    # post-filter the page held 350; an iterative scan keeps walking the graph
    # until k live rows are found (pgvector 0.8, hnsw.max_scan_tuples caps it).
    db.execute("SET hnsw.iterative_scan = relaxed_order")
    return db.execute(
        f"SELECT * FROM (SELECT image_id, v <=> ? AS distance FROM {table} e"
        f" JOIN images i ON i.id = e.image_id AND i.state = 'live'"
        " ORDER BY v <=> ? LIMIT ?) t ORDER BY distance", (q, q, k)
    ).fetchall()
