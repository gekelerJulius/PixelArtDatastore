"""Embeddings: SigLIP2 for pixels, Qwen3-Embedding for descriptions.

Models load lazily and one at a time — 12GB of VRAM is not enough to keep a
VLM and both embedders resident.
"""
import numpy as np
import torch
from PIL import Image

from . import ingest
from .db import vec_table
from .util import tmap

IMAGE_MODEL = "google/siglip2-so400m-patch14-384"
TEXT_MODEL = "Qwen/Qwen3-Embedding-0.6B"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
_loaded = {}


def _load(kind):
    from transformers import AutoModel, AutoProcessor, AutoTokenizer

    if kind in _loaded:
        return _loaded[kind]
    _loaded.clear()  # only one model in VRAM at a time
    torch.cuda.empty_cache()
    if kind == "image":
        m = AutoModel.from_pretrained(IMAGE_MODEL, dtype=torch.float16).to(DEVICE).eval()
        _loaded[kind] = (m, AutoProcessor.from_pretrained(IMAGE_MODEL))
    else:
        m = AutoModel.from_pretrained(TEXT_MODEL, dtype=torch.float16).to(DEVICE).eval()
        _loaded[kind] = (m, AutoTokenizer.from_pretrained(TEXT_MODEL, padding_side="left"))
    return _loaded[kind]


def _norm(x):
    x = getattr(x, "pooler_output", x)  # transformers 5 wraps features in an output object
    return (x / x.norm(dim=-1, keepdim=True)).float().cpu().numpy()


def _open(p):
    try:
        with Image.open(p) as im:
            return im.convert("RGB")
    except Exception:
        return None


@torch.inference_mode()
def image_batches(paths, batch=32, workers=4):
    """Yields (paths, L2-normalised vectors) a batch at a time.

    Decoding and preprocessing are two thirds of this stage - measured at 0.71s
    decode + 1.66s preprocess against 1.07s on the GPU for 64 images - and they
    ran on the same thread as the forward pass, so the card sat idle for both.
    Threads prepare the next batches while the GPU works on this one; PIL and
    the processor's numpy both release the GIL, so they actually overlap.
    """
    model, proc = _load("image")

    def prep(chunk):
        # errors come back as a missing path, not an exception: this stage gates
        # every stage below it, so one unreadable file out of 600k must not take
        # its batch - and with it the pipeline - down.
        got = [(p, im) for p, im in ((p, _open(p)) for p in chunk) if im]
        if not got:
            return [], None
        return ([p for p, _ in got],
                proc(images=[im for _, im in got], return_tensors="pt"))

    chunks = (paths[i:i + batch] for i in range(0, len(paths), batch))
    for chunk, px in tmap(prep, chunks, workers):
        if px is None:
            continue
        yield chunk, _norm(model.get_image_features(**px.to(DEVICE, torch.float16)))


def images(paths, batch=32):
    """L2-normalised image vectors, so cosine similarity is a plain dot product."""
    out = [v for _, v in image_batches(paths, batch)]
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


def store(db, table, ids, vecs):
    vec_table(db, table, vecs.shape[1])
    db.executemany(
        f"INSERT OR REPLACE INTO {table} (image_id, embedding) VALUES (?, ?)",
        [(int(i), v.astype(np.float32).tobytes()) for i, v in zip(ids, vecs)],
    )
    db.commit()


def run_images(db, batch=32, limit=None, where="1"):
    """Embed every image without a vector yet. Resumable; yields progress counts."""
    vec_table(db, "emb_image", 1152)
    # NOT IN, not NOT EXISTS: the correlated form asks the vec0 virtual table one
    # question per image, and sqlite-vec answers each by walking its chunks -
    # 10.0s to find 256 pending rows out of 673k. As a list subquery it reads the
    # id column once into a transient index: same answer, 0.57s.
    rows = db.execute(
        f"SELECT id, COALESCE(clean_path, path) path FROM images WHERE ({where}) AND"
        " id NOT IN (SELECT image_id FROM emb_image) ORDER BY id"
        + (f" LIMIT {int(limit)}" if limit else "")
    ).fetchall()
    # one prefetching pass over the whole chunk, not a fresh one per batch:
    # restarting it every 32 images gave the prefetch nothing to run ahead of
    by_path = {r["path"]: r["id"] for r in rows}
    got, done = set(), 0
    for paths, vecs in image_batches([r["path"] for r in rows], batch):
        store(db, "emb_image", [by_path[p] for p in paths], vecs)
        got.update(paths)
        done += len(paths)
        yield done, len(rows)
    # anything that never came back could not be decoded. Deal with it here, or
    # it is pending again next chunk - forever, at the head of the same query.
    for path, id_ in by_path.items():
        if path not in got:
            ingest.unusable(db, id_, "cannot decode")


def run_texts(db, batch=16, limit=None):
    """Embed one description per image: the reconciled caption if attrs has
    written one, otherwise every captioner's text concatenated."""
    vec_table(db, "emb_text", 1024)
    # the reconciled `merged` caption wins outright where attrs has produced
    # one: concatenating it with the raw captions would put the very
    # hallucinations it resolved back into the vector.
    rows = db.execute(
        "SELECT image_id, COALESCE(max(CASE WHEN model='merged' THEN text END),"
        " group_concat(text, ' ')) FROM captions "
        "WHERE image_id NOT IN (SELECT image_id FROM emb_text) GROUP BY image_id"
        + (f" LIMIT {int(limit)}" if limit else "")
    ).fetchall()
    for i in range(0, len(rows), batch):
        chunk = rows[i:i + batch]
        store(db, "emb_text", [r[0] for r in chunk], texts([r[1] for r in chunk], batch))
        yield i + len(chunk), len(rows)


@torch.inference_mode()
def query_text(strings):
    """Encode text with SigLIP2's *text* tower — same space as the image vectors,
    so a phrase can be matched against images that were never captioned."""
    from transformers import AutoTokenizer

    model, _ = _load("image")
    tok = AutoTokenizer.from_pretrained(IMAGE_MODEL)
    b = tok(strings, padding="max_length", max_length=64, truncation=True,
            return_tensors="pt").to(DEVICE)
    return _norm(model.get_text_features(**b))


def search(db, query, k=10, table="emb_image"):
    vecs = query_text([query]) if table == "emb_image" else texts([query])
    return db.execute(
        f"SELECT image_id, distance FROM {table} WHERE embedding MATCH ? AND k=? "
        "ORDER BY distance", (vecs[0].tobytes(), k)
    ).fetchall()
