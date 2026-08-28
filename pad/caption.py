"""Caption ensemble: several VLMs, each keeping its own opinion.

Every backend takes a PIL image and returns free text. Nobody is asked for
structured output — merging into style/perspective/objects happens later, in
attrs.py, over all the descriptions at once.
"""
import base64
import collections
import io
import json
import time
import urllib.request

import torch
from PIL import Image

from . import ingest
from .util import tmap

PROMPT = (
    "This is a pixel art sprite, shown enlarged. Describe it in two or three "
    "sentences: what object or character it depicts, the viewing perspective "
    "(side view, top-down, isometric, front-facing, 3/4), the art style, and "
    "the dominant colours. Describe only what is visible."
)
MIN_PX = 384          # VLM vision encoders see mush below this
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
_loaded = {}


def prepare(path):
    """Nearest-neighbour upscale, so a 24x24 sprite stays crisp squares.

    None for a file that will not decode: like the embed stage, one bad file
    must lose only itself, not the chunk and every stage below this one.
    """
    try:
        im = Image.open(path).convert("RGB")
    except Exception:
        return None
    k = max(1, -(-MIN_PX // max(im.size)))  # ceil
    return im.resize((im.width * k, im.height * k), Image.NEAREST) if k > 1 else im


def _chunks(it, n):
    chunk = []
    for x in it:
        chunk.append(x)
        if len(chunk) == n:
            yield chunk
            chunk = []
    if chunk:
        yield chunk


def _load(name, loader):
    if name not in _loaded:
        _loaded.clear()  # 12GB of VRAM holds exactly one of these
        torch.cuda.empty_cache()
        _loaded[name] = loader()
    return _loaded[name]


# --- ollama backend: no python model code, unloads itself -------------------

def ollama(images, model="qwen3-vl:8b", prompt=PROMPT, host="http://localhost:11434"):
    for im in images:
        buf = io.BytesIO()
        im.save(buf, format="PNG")
        body = json.dumps({
            "model": model, "prompt": prompt, "stream": False,
            "images": [base64.b64encode(buf.getvalue()).decode()],
        }).encode()
        req = urllib.request.Request(f"{host}/api/generate", body,
                                     {"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=300) as r:
            yield json.loads(r.read())["response"].strip()


# --- transformers backends --------------------------------------------------

def _hf_chat(repo, images, prompt=PROMPT, four_bit=True, max_new=160):
    from transformers import AutoModelForImageTextToText, AutoProcessor, BitsAndBytesConfig

    def load():
        kw = {"dtype": torch.float16, "device_map": DEVICE}
        if four_bit:
            kw["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True, bnb_4bit_compute_dtype=torch.float16,
                bnb_4bit_quant_type="nf4")
        return (AutoModelForImageTextToText.from_pretrained(repo, **kw).eval(),
                AutoProcessor.from_pretrained(repo))

    model, proc = _load(repo, load)
    for im in images:
        msgs = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": prompt}]}]
        text = proc.apply_chat_template(msgs, add_generation_prompt=True)
        batch = proc(text=[text], images=[im], return_tensors="pt").to(model.device)
        with torch.inference_mode():
            out = model.generate(**batch, max_new_tokens=max_new, do_sample=False)
        yield proc.decode(out[0][batch["input_ids"].shape[1]:],
                          skip_special_tokens=True).strip()


def internvl(images, prompt=PROMPT):
    yield from _hf_chat("OpenGVLab/InternVL3_5-8B-HF", images, prompt)


def joycaption(images, prompt=PROMPT):
    yield from _hf_chat("fancyfeast/llama-joycaption-beta-one-hf-llava", images, prompt)


def florence(images, task="<MORE_DETAILED_CAPTION>", batch=16):
    """Fast and small — the only backend cheap enough for the whole corpus."""
    from transformers import AutoProcessor, Florence2ForConditionalGeneration

    # the community checkpoint is the one transformers supports natively;
    # microsoft/Florence-2-large still ships transformers-4 era remote code
    repo = "florence-community/Florence-2-large"
    model, proc = _load(repo, lambda: (
        Florence2ForConditionalGeneration.from_pretrained(
            repo, dtype=torch.float16).to(DEVICE).eval(),
        AutoProcessor.from_pretrained(repo)))
    # the processor (a bicubic resize to 768x768 per image) is 25ms/image against
    # generate's 111ms, and it ran on the thread that was about to sit in
    # generate() - 18% of this stage with the card idle for all of it. Same trick
    # embed.image_batches uses: prepare the next batches on threads.
    def prep(chunk):
        return chunk, proc(text=[task] * len(chunk), images=chunk,
                           return_tensors="pt", padding=True)

    for chunk, b in tmap(prep, _chunks(images, batch), workers=2):
        b = b.to(DEVICE, torch.float16)
        with torch.inference_mode():
            # greedy, not beams: 3x the speed and the captions are indistinguishable
            out = model.generate(**b, max_new_tokens=200, num_beams=1, do_sample=False)
        for im, text in zip(chunk, proc.batch_decode(out, skip_special_tokens=False)):
            out_text = proc.post_process_generation(
                text, task=task, image_size=im.size)[task]
            # batching pads to the longest caption in the chunk and
            # post_process_generation hands the <pad> run straight through
            yield out_text.replace("<pad>", "").strip()


BACKENDS = {
    "qwen3-vl:8b": ollama,
    "florence2": florence,
    "internvl3.5-8b": internvl,
    "joycaption": joycaption,
}


def run(db, backend, limit=None, where="1", batch_commit=20):
    """Caption every image this backend hasn't seen yet. Resumable.

    The heavy VLMs cost ~8s an image, so they get pointed at a subset via
    `where` (any SQL over the images table); Florence is cheap enough for all.
    """
    rows = db.execute(
        f"SELECT id, COALESCE(clean_path, path) path FROM images i WHERE ({where}) AND"
        " NOT EXISTS (SELECT 1 FROM captions c WHERE c.image_id = i.id AND c.model = ?)"
        " ORDER BY id" + (f" LIMIT {int(limit)}" if limit else ""),
        (backend,),
    ).fetchall()
    fn = BACKENDS[backend]
    # prepare() is a decode plus a nearest-neighbour upscale per image, and it
    # ran on the thread that was about to sit in model.generate(). Read ahead.
    # The rows ride alongside in a queue rather than a zip(), because the
    # undecodable ones drop out of the stream the backend sees.
    inflight = collections.deque()

    def stream():
        for r, im in zip(rows, tmap(prepare, (r["path"] for r in rows), workers=4)):
            if im is None:
                ingest.unusable(db, r["id"], "cannot decode")
                continue
            inflight.append(r)
            yield im

    for n, text in enumerate(fn(stream()), 1):
        row = inflight.popleft()
        db.execute("INSERT OR REPLACE INTO captions VALUES (?,?,?,?)",
                   (row["id"], backend, text, time.time()))
        if n % batch_commit == 0:
            db.commit()
        yield row["path"], text
    db.commit()
