"""Caption ensemble: several VLMs, each keeping its own opinion.

Every backend takes a PIL image and returns free text. Nobody is asked for
structured output — merging into style/perspective/objects happens later, in
attrs.py, over all the descriptions at once.
"""
import base64
import collections
import contextlib
import io
import json
import time
import urllib.request

import torch
from PIL import Image

from . import ingest
from .util import tmap

# Subject first, and no mention of a "sprite" or a "character" anywhere in the
# instruction. The previous wording ("what object or character it depicts")
# primed every VLM to find a character: it read seed pods as two humanoids and
# a clock gear train as a face. Naming the subject before describing anything
# else stops the model committing to a reading it then has to justify. Measured
# on the game-asset set: subject accuracy 0.32 -> 0.40 for qwen3-vl, same model,
# same images.
PROMPT = (
    "Pixel art, shown enlarged. First name what it depicts in one short noun "
    "phrase, as concretely as you can. Then, in one sentence, give the viewing "
    "perspective (side view, top-down, isometric, front-facing, 3/4), the art "
    "style and the dominant colours. Describe only what is visible, and do not "
    "guess a character where there is none: if it is an object, a tile, an "
    "icon or a symbol, say so."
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

def _post(host, path, obj):
    req = urllib.request.Request(f"{host}{path}", json.dumps(obj).encode(),
                                 {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=300) as r:
        return json.loads(r.read())


def ollama(images, model="qwen3-vl:8b", prompt=PROMPT, host="http://localhost:11434"):
    """ollama keeps the model resident for five minutes after the last request,
    and 6.7GB of a 12GB card is enough to OOM whichever torch backend runs
    next. Hand the card back when the batch is done."""
    try:
        yield from _ollama(images, model, prompt, host)
    finally:
        with contextlib.suppress(Exception):
            _post(host, "/api/generate", {"model": model, "keep_alive": 0})


def _ollama(images, model, prompt, host):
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
                bnb_4bit_quant_type="nf4",
                # the vision tower stays in fp16. It is a rounding error of the
                # total size, and quantising it puts a 4-bit Params4bit through
                # torch's fused multi_head_attention_forward, which reads the
                # packed weight's flattened shape: "mat1 and mat2 shapes cannot
                # be multiplied (1x1152 and 1x331776)".
                llm_int8_skip_modules=["vision_tower", "multi_modal_projector",
                                       "vision_model", "lm_head"])
        return (AutoModelForImageTextToText.from_pretrained(repo, **kw).eval(),
                AutoProcessor.from_pretrained(repo))

    model, proc = _load(repo, load)
    # two chat-template dialects. Qwen/InternVL want content as a list of parts
    # and place the image token themselves; LLaVA-style ones (JoyCaption) want
    # a plain string and the processor inserts the image. Asking the wrong one
    # is a jinja error, not a bad caption, so try and fall back.
    parts = [{"role": "user",
              "content": [{"type": "image"}, {"type": "text", "text": prompt}]}]
    plain = [{"role": "system", "content": "You are a helpful image captioner."},
             {"role": "user", "content": prompt}]
    try:
        text = proc.apply_chat_template(parts, tokenize=False, add_generation_prompt=True)
    except Exception:
        text = proc.apply_chat_template(plain, tokenize=False, add_generation_prompt=True)
    for im in images:
        batch = proc(text=[text], images=[im], return_tensors="pt").to(model.device)
        with torch.inference_mode():
            out = model.generate(**batch, max_new_tokens=max_new, do_sample=False)
        yield proc.decode(out[0][batch["input_ids"].shape[1]:],
                          skip_special_tokens=True).strip()


def tagger(images, repo="SmilingWolf/wd-eva02-large-tagger-v3", batch=32, thresh=0.35):
    """Danbooru-style tags from a 315M illustration tagger, as a comma list.

    Not a describer and not asked to be one: it names what it recognises and
    says nothing otherwise, which is the opposite failure mode to a VLM's
    confident invention. Cheap enough for the whole corpus (a ViT-L forward,
    no generation), so it is the second opinion florence2 never had.
    """
    import csv
    import timm
    from huggingface_hub import hf_hub_download

    def load():
        m = timm.create_model(f"hf-hub:{repo}", pretrained=True).eval().to(DEVICE).half()
        tf = timm.data.create_transform(**timm.data.resolve_data_config({}, model=m))
        with open(hf_hub_download(repo, "selected_tags.csv")) as f:
            names = [r["name"].replace("_", " ") for r in csv.DictReader(f)]
        return m, tf, names

    model, tf, names = _load(repo, load)

    def prep(im):
        # the tagger is trained on illustrations padded to square on white, and
        # a sprite on a black RGB background reads as a silhouette to it
        side = max(im.size)
        bg = Image.new("RGB", (side, side), (255, 255, 255))
        bg.paste(im, ((side - im.width) // 2, (side - im.height) // 2))
        return tf(bg)

    for chunk in _chunks(images, batch):
        x = torch.stack([prep(im) for im in chunk]).to(DEVICE, torch.half)
        with torch.inference_mode():
            p = torch.sigmoid(model(x)).float().cpu().numpy()
        for row in p:
            hit = row.argsort()[::-1]
            yield ", ".join(names[i] for i in hit if row[i] >= thresh) or "no confident tags"


def internvl(images, prompt=PROMPT):
    yield from _hf_chat("OpenGVLab/InternVL3_5-8B-HF", images, prompt)


def joycaption(images, prompt=PROMPT):
    # quantised here rather than pulled pre-quantised: the community NF4 repos
    # quantise the vision tower too, and that checkpoint cannot run at all.
    yield from _hf_chat("fancyfeast/llama-joycaption-beta-one-hf-llava",
                        images, prompt)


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
    "qwen3.5-hybrid": lambda ims, **kw: ollama(ims, model="qwen3.5-hybrid:latest", **kw),
    "wd-tagger": tagger,
    "florence2": florence,
    "internvl3.5-8b": internvl,
    "joycaption": joycaption,
}


def run(db, backend, limit=None, where="1", batch_commit=20, order="i.id"):
    """Caption every image this backend hasn't seen yet. Resumable.

    The heavy VLMs cost ~5s an image against Florence's ~0.1s, so they will
    never finish a corpus this size: `order` decides what they do get to. The
    default is by id; the pipeline sends them at images with no title or
    description first, because those are the ones with no better source than a
    model in the first place.
    """
    rows = db.execute(
        f"SELECT id, COALESCE(clean_path, path) path FROM images i WHERE ({where}) AND"
        " NOT EXISTS (SELECT 1 FROM captions c WHERE c.image_id = i.id AND c.model = ?)"
        f" ORDER BY {order}" + (f" LIMIT {int(limit)}" if limit else ""),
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
