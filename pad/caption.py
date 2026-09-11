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
import os
import sqlite3
import time
import urllib.request

import numpy as np
import torch
from PIL import Image

from . import dupes, ingest
from .db import commit_retry
from .util import tmap, urlopen_retry

# Read by the ollama and HF-chat backends only: Florence-2 is task-token driven
# and florence() below sends <MORE_DETAILED_CAPTION> instead, so the captioner
# most of this corpus has never sees a word of this.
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
LLM_MAX_PX = 768      # vision tokens scale with the image; see llamaswap()
# llama-swap's concurrencyLimit on qwen3-vl is the ceiling; the surplus 429s.
PARALLEL = int(os.environ.get("PAD_LLM_PARALLEL", 6))
COMMIT_EVERY = 10.0     # seconds of captioning a crash may cost
MIN_PX = 384          # VLM vision encoders see mush below this
MAX_PX = 2048         # ...and nothing above this survives the 384px resize
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
_loaded = {}


def prepare(path):
    """Nearest-neighbour upscale, so a 24x24 sprite stays crisp squares.

    None for a file that will not decode: like the embed stage, one bad file
    must lose only itself, not the chunk and every stage below this one.
    """
    try:
        im = Image.open(path)
        # Ceiling first, before convert() ever allocates: every caller reads
        # COALESCE(clean_path, path), so a file the clean stage could not
        # restore arrives here as the scraped original - and those go up to
        # 12000x17300, which is 622 MB per RGB copy. image_batches keeps eight
        # in flight, and the pipeline parent reached 44 GB of anon and was
        # oom-killed inside a minute of starting. clean.restore has gone
        # through features.fit for exactly this reason since a 20000x20000
        # canvas asked for 90 GB; this path had no ceiling at all. NEAREST for
        # the same reason fit() uses it (an averaging filter invents
        # in-between colours), and thumbnail() rather than resize() because it
        # drafts an oversize JPEG down during the decode itself.
        im.thumbnail((MAX_PX, MAX_PX), Image.NEAREST)
        im = im.convert("RGB")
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


def llamaswap(images, model="qwen3-vl", prompt=PROMPT,
              host="http://127.0.0.1:8090/v1", max_new=160, workers=None):
    """The llama.cpp GGUF endpoint attrs already talks to, used as a captioner.

    Same weights as the ollama backend above and 25x its rate: 0.4s an image
    against ~10s, because llama-swap keeps the model resident with the vision
    tower on the GPU. The 2026-09-01 bench that rejected qwen3-vl:8b measured
    the ollama path at Q4_K_M and is not evidence about this one.
    `enable_thinking` off, or Qwen spends the whole budget thinking and returns
    an empty string with no error - which looks exactly like a working run.

    Six requests in flight, not one: measured on 32 pxart images, 46.3 img/min
    at 1, 70.3 at 2, 105.6 at 4 - 2.3x, and it turns the pxart slice from ~1.9h
    into ~50m and reddit:PixelArt from ~108h into ~40h. The ceiling is
    llama-swap's `concurrencyLimit` on this model, which 429s the surplus in
    5ms rather than queueing it, so this constant and that number move together
    and neither may lead. It is the same constant as `attrs.PARALLEL` now, and
    for a reason: both stages talk to one resident model, which is what stops
    the pipeline swapping the card's contents every time it alternates lanes.

    Six and not eight, and it was the image path that decided it: `-np 8` ran
    480 rows of `attrs` text and then segfaulted the server on the first
    captioner request. Six holds a 1500-image soak at 184.3 img/min against
    155.5 at four, on the same reddit:IndieDev rows (docs/measured/throughput.md § 14g).

    Every img/min in this docstring was measured before 2026-09-04, when the
    endpoint was still auto-fitting its layer split and running a third of them
    on the CPU; `-ngl 99` there is 85 -> 200 img/min (docs/measured/README.md 14f), so
    read the absolute numbers as 2.35x low. The ratios they were measured for
    still hold - the card is at 92% util now, so six in flight is if anything
    more saturating than four was.
    """
    def one(im):
        # 768, not prepare()'s 2048: this model's vision tokens scale with the
        # image, and on the 80 labelled reddit:PixelArt rows (a third of them
        # wider than 768) capping here is 87.3 -> 132.1 img/min for the same
        # subject accuracy, 0.444 either way. 512 is faster still and does lose
        # it (0.389), so this is the knee, not the floor. Capped here rather
        # than in prepare() because MAX_PX feeds every backend, and florence2's
        # 694k captions were written at the old size.
        if max(im.size) > LLM_MAX_PX:
            im = im.copy()
            im.thumbnail((LLM_MAX_PX, LLM_MAX_PX), Image.NEAREST)
        buf = io.BytesIO()
        im.save(buf, format="PNG")
        body = json.dumps({
            "model": model, "max_tokens": max_new, "temperature": 0,
            "chat_template_kwargs": {"enable_thinking": False},
            "messages": [{"role": "user", "content": [
                {"type": "text", "text": prompt},
                {"type": "image_url", "image_url": {"url": "data:image/png;base64,"
                 + base64.b64encode(buf.getvalue()).decode()}}]}],
        }).encode()
        req = urllib.request.Request(f"{host}/chat/completions", body,
                                     {"Content-Type": "application/json"})
        resp = urlopen_retry(req)
        return json.loads(resp)["choices"][0]["message"]["content"].strip()

    # `workers` is not a tuning knob: it is the server's slot count, and a
    # client that leads it gets 429s in 5ms. It is an argument only because a
    # challenger served on another port (see CHALLENGER below) has its own.
    yield from tmap(one, images, workers=workers or PARALLEL)


# --- transformers backends --------------------------------------------------

def _hf_chat(repo, images, prompt=PROMPT, four_bit=True, max_new=160, attn=None):
    from transformers import AutoModelForImageTextToText, AutoProcessor, BitsAndBytesConfig

    def load():
        # trust_remote_code: the incumbents here are all native, but every
        # challenger worth benching arrives as an auto_map (Eagle2.5) months
        # before transformers has a class for it.
        kw = {"dtype": torch.float16, "device_map": DEVICE, "trust_remote_code": True}
        if attn:
            # a checkpoint whose config asks for an attention its own remote
            # code does not implement: Eagle2.5 ships _attn_implementation:
            # flash_attention_2 and then refuses it at __init__ ("does not
            # support Flash Attention 2 yet"). Written onto the config rather
            # than passed as attn_implementation=, which its custom
            # Eagle2_5_VLConfig re-asserts from its own default.
            from transformers import AutoConfig, PretrainedConfig
            cfg = AutoConfig.from_pretrained(repo, trust_remote_code=True)
            # every sub-config, not just the top one: the tower that asks for
            # flash_attention_2 is whichever one the checkpoint wrote it into.
            for c in [cfg] + [v for v in vars(cfg).values()
                              if isinstance(v, PretrainedConfig)]:
                c._attn_implementation = attn
                c._attn_implementation_autoset = True
            kw["config"] = cfg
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
        try:
            m = AutoModelForImageTextToText.from_pretrained(repo, **kw)
        except ValueError:
            # a remote-code VLM maps its class under AutoModel and nothing
            # else (Eagle2.5's auto_map), so the ITT factory does not know its
            # config at all. Same weights, same .generate.
            from transformers import AutoModel
            m = AutoModel.from_pretrained(repo, **kw)
        return m.eval(), AutoProcessor.from_pretrained(repo, trust_remote_code=True)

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
        # transformers' generate returns prompt + completion; a remote-code
        # one may return the completion alone (Eagle2.5 does), and slicing the
        # prompt off that is an empty string for every image - which reads
        # exactly like a model that captions nothing.
        seq = out[0]
        n_in = batch["input_ids"].shape[1]
        yield proc.decode(seq[n_in:] if seq.shape[0] > n_in else seq,
                          skip_special_tokens=True).strip()


# Tags this model emits about our domain rather than about the picture, dropped
# at the source rather than filtered by every reader (align and the merge both
# read this text as subject words).
#
# "pokemon (creature)" is on 196,494 of 694,688 tagged images (28.3%) and 830
# of those (0.4%) have any other captioner or the artist's own title saying
# "pokemon": it is what a Danbooru tagger calls a small round non-human sprite,
# which is most of the corpus. Median rank 4, so it outscores real tags.
#
# The four ratings are category 9 in selected_tags.csv - not content at all,
# and "general" alone is on 96.3% of rows. "censored"/"mosaic censoring"
# (9.3%/7.2%) is the tagger reading pixelation itself as censoring, which is
# the one thing every image here has.
DROP_TAGS = {"pokemon (creature)",
             "general", "sensitive", "questionable", "explicit",
             "censored", "mosaic censoring"}


def tagger(images, repo="SmilingWolf/wd-eva02-large-tagger-v3", batch=32,
           thresh=0.35, scores=False):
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
        # 45 -> 58 img/s measured (batch 32, fp16), for a one-off ~32s compile:
        # 4.3 hours over the corpus instead of 5.5. channels_last was tried in
        # the same sweep and gave nothing - this is a ViT, there is no conv for
        # it to help. Batch size is irrelevant above 16 (45 img/s at 16, 32, 64
        # and 128 alike): the card is saturated by one image's worth of work.
        # resolve the transform off the real module first: timm reads the
        # pretrained_cfg through it, and OptimizedModule forwards neither that
        # nor len() ("Eva does not support len()").
        tf = timm.data.create_transform(**timm.data.resolve_data_config({}, model=m))
        m = torch.compile(m)
        with open(hf_hub_download(repo, "selected_tags.csv")) as f:
            names = [r["name"].replace("_", " ") for r in csv.DictReader(f)]
        return m, tf, names

    model, tf, names = _load(repo, load)

    def prep(chunk):
        # the tagger is trained on illustrations padded to square on white, and
        # a sprite on a black RGB background reads as a silhouette to it.
        # 18.4ms an image against the forward pass's 17, and it ran on the
        # thread that was about to sit in model() - so it is hoisted onto
        # tmap's threads and disappears behind the card, exactly as
        # florence()'s processor and embed.image_batches' decode already are.
        # Deliberately *not* made faster: folding the two resamples into one
        # nearest resize to 448 is 3.4x quicker and changes the tags (mean
        # Jaccard 0.84 over 64 images), and there is no labelled set here to
        # say which set is better. Hidden cost is not worth a silent change.
        # BGR, not RGB. The v3 weights were trained through cv2 and the timm
        # port kept that channel order; nothing in pretrained_cfg says so.
        # Measured: a solid (220,40,30) square tags "blue theme" 0.99 /
        # "blue background" 0.89 fed as RGB, and "red theme" 0.95 /
        # "red background" 0.92 with the channels swapped; a green square is
        # unchanged, green being the swap's fixed point. That is the "blue
        # fire" on every orange flame in the corpus.
        def one(im):
            side = max(im.size)
            bg = Image.new("RGB", (side, side), (255, 255, 255))
            bg.paste(im, ((side - im.width) // 2, (side - im.height) // 2))
            return tf(Image.merge("RGB", bg.split()[::-1]))
        x = torch.stack([one(im) for im in chunk])
        # the last batch of a chunk is short, and a compiled graph is keyed on
        # its input shape: letting it through recompiles (~30s) at the end of
        # every pipeline chunk, forever. Pad it up and drop the extras below.
        return x, len(chunk)

    for x, n in tmap(prep, _chunks(images, batch), workers=3):
        if len(x) < batch:
            x = torch.cat([x, x[-1:].expand(batch - len(x), -1, -1, -1)])
        with torch.inference_mode():
            p = torch.sigmoid(model(x.to(DEVICE, torch.half))).float().cpu().numpy()
        for row in p[:n]:
            # threshold first, then sort the survivors: a full argsort of
            # ~10k tag scores per image to read the dozen above 0.35
            hit = sorted(np.flatnonzero(row >= thresh), key=lambda i: -row[i])
            keep = [i for i in hit if names[i] not in DROP_TAGS]
            text = ", ".join(names[i] for i in keep) or "no confident tags"
            # `scores` is off for the pipeline, which stores the string and
            # nothing else. Entry 23 wants the probability the threshold throws
            # away, and it is the same forward pass - so the kill-gate can be
            # measured on a few hundred images without a corpus re-tag, and
            # without a second copy of prep()'s BGR/pad rules to get wrong.
            yield (text, {names[i]: float(row[i]) for i in keep}) if scores else text


# A GGUF challenger is served by a llama-server this bench starts itself
# (probes/serve-gguf.sh), on a port of its own. Deliberately not an entry in
# /home/juli/Projects/locag/config/llama-swap.yaml: that config serves three
# live stages, and editing it to score a candidate restarts all three and
# swaps the card's contents. One slot, because these are the models being
# measured *because* they barely fit - PAD_GGUF_PARALLEL when one has room.
CHALLENGER = os.environ.get("PAD_GGUF_HOST", "http://127.0.0.1:8099/v1")
GGUF_PARALLEL = int(os.environ.get("PAD_GGUF_PARALLEL", 1))


def gguf(images, model, prompt=PROMPT):
    yield from llamaswap(images, model=model, prompt=prompt, host=CHALLENGER,
                         workers=GGUF_PARALLEL)


def eagle(images, prompt=PROMPT):
    """nvidia/Eagle2.5-8B, the same 4-bit HF path joycaption competes on.

    Its vision tower is `siglip2-so400m-patch16-512`, i.e. our own `naflex`, so
    what is being asked here is whether its 8B decoder reads a sprite better
    than florence2's 0.77B - the pitch on its card (512-frame video
    long-context) is nothing to this corpus.
    """
    repo = "nvidia/Eagle2.5-8B"
    # Its remote code pins the SigLIP tower to flash_attention_2 in the line
    # that constructs it (modeling_eagle2_5_vl.py:98), whatever the config
    # says - and flash-attn publishes an sdist only, i.e. hours of nvcc for an
    # attention transformers already has. The tower is the stock
    # SiglipVisionModel, so the fix is to undo that one assignment as it is
    # built; everything else about the checkpoint runs as shipped.
    import sys

    from transformers.dynamic_module_utils import get_class_from_dynamic_module
    # Its image processor imports a name transformers 5 renamed. One alias, not
    # a fork of the file: the class behind it is the same kwargs TypedDict.
    import transformers.image_processing_utils_fast as ipf
    if not hasattr(ipf, "DefaultFastImageProcessorKwargs"):
        ipf.DefaultFastImageProcessorKwargs = ipf.ImagesKwargs
    cls = get_class_from_dynamic_module(
        "modeling_eagle2_5_vl.Eagle2_5_VLForConditionalGeneration", repo)
    mod = sys.modules[cls.__module__]
    if not getattr(mod, "_pad_patched", False):
        real, mod._pad_patched = mod.SiglipVisionModel, True
        mod.SiglipVisionModel = lambda cfg, _r=real: _r(
            cfg.__class__.from_dict({**cfg.to_dict(), "_attn_implementation": "sdpa"}))
        # ...and the checkpoint is written against transformers 4.57, whose
        # __init__ did the work `post_init` does in 5.x: without it the model
        # reaches the loader with no `all_tied_weights_keys` and dies there.
        # tie_word_embeddings is false here, so the map it computes is empty
        # and calling it costs nothing but the attributes.
        init = cls.__init__
        cls.__init__ = lambda self, config, *a, _i=init, **k: (
            _i(self, config, *a, **k), self.post_init())[0]
    yield from _hf_chat(repo, images, prompt, attn="sdpa")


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
            # greedy, not beams: 3x the speed and the captions are
            # indistinguishable - and so are the beams from each other, which
            # kills the obvious use for them. Asked for five, Florence-2
            # returns one hypothesis in five costumes: on 150 images it had
            # already failed, re-ranking five beams by align lifted 0.009 over
            # a null where the single greedy caption lifts 0.014. Sampling and
            # the other task tokens do differ, and are still wrong; wd-tagger
            # is wrong on the same images. docs/model-research.md has the
            # table. The answer for those rows is neighbours, not more beams.
            out = model.generate(**b, max_new_tokens=200, num_beams=1, do_sample=False)
        for im, text in zip(chunk, proc.batch_decode(out, skip_special_tokens=False)):
            out_text = proc.post_process_generation(
                text, task=task, image_size=im.size)[task]
            # batching pads to the longest caption in the chunk and
            # post_process_generation hands the <pad> run straight through
            yield out_text.replace("<pad>", "").strip()


BACKENDS = {
    "qwen3-vl:8b": ollama,
    "qwen3-vl": llamaswap,
    "qwen3.5-hybrid": lambda ims, **kw: ollama(ims, model="qwen3.5-hybrid:latest", **kw),
    "wd-tagger": tagger,
    "florence2": florence,
    "internvl3.5-8b": internvl,
    "joycaption": joycaption,
    "eagle2.5-8b": eagle,
    # slot 4/5 challengers, each served on CHALLENGER by name
    "qwen3.8-27b": lambda ims, **kw: gguf(ims, "qwen3.8-27b", **kw),
    "spark-x2.5-4b": lambda ims, **kw: gguf(ims, "spark-x2.5-4b", **kw),
}


def spool(db):
    """Attach the caption spool and return `drain(block=False)`.

    The captioner is the one stage whose work is worth more than the write it
    ends in: an image is ~1.2s of card, and `pad variants` holds the store's
    write lock across minutes of computation, so a pass that writes straight to
    `captions` spends that time asleep in `commit_retry` with the GPU idle - 25
    minutes of it on 2026-09-03, and two deaths before that. Rows go to a
    second file instead, which nothing else opens and so is never busy, and
    move across when the store happens to be free.

    `drain()` is best-effort: busy_timeout drops to 200ms so a locked store
    costs a fifth of a second rather than five minutes, and the rows simply
    stay spooled. `drain(block=True)` is the one at each end of a pass, which
    waits like any other write - and if even that fails, the spool file is
    still there and the next run hands it over. `run` counts a spooled caption
    as done, so nothing is captioned twice while it waits.
    """
    attached = {r[1] for r in db.execute("PRAGMA database_list")}
    if "spool" not in attached:     # the pipeline calls run() once per chunk
        path = db.execute("PRAGMA database_list").fetchone()[2]
        # "" for a :memory: store, which ATTACH reads as a private temp
        # database: the tests get a real spool, with no file and no special
        # case here.
        db.execute("ATTACH DATABASE ? AS spool",
                   (f"{path}-captions" if path else "",))
    db.execute("CREATE TABLE IF NOT EXISTS spool.captions ("
               " image_id INTEGER NOT NULL, model TEXT NOT NULL,"
               " text TEXT NOT NULL, created_at REAL NOT NULL,"
               " PRIMARY KEY (image_id, model))")
    db.commit()

    def move():
        db.execute("INSERT OR REPLACE INTO captions"
                   " SELECT * FROM spool.captions")
        db.execute("DELETE FROM spool.captions")

    def drain(block=False):
        if block:
            return commit_retry(db, move)
        db.execute("PRAGMA busy_timeout=200")
        try:
            move()
            db.commit()
        except sqlite3.OperationalError:
            db.rollback()   # the INSERT is what blocks, so nothing landed
        finally:
            db.execute("PRAGMA busy_timeout=300000")

    return drain


def run(db, backend, limit=None, where="1", order="i.id",
        redo=None):
    """Caption every image this backend hasn't seen yet. Resumable.

    The heavy VLMs cost ~5s an image against Florence's ~0.1s, so they will
    never finish a corpus this size: `order` decides what they do get to. The
    default is by id; the pipeline sends them at images with no title or
    description first, because those are the ones with no better source than a
    model in the first place.
    """
    drain = spool(db)
    drain()             # anything a previous run could not hand over. Not
                        # blocking: a pass has to be able to start while
                        # another stage holds the lock, which is the point.
    # `redo` re-captions rows this backend has already answered, overwriting
    # them: the writes are INSERT OR REPLACE, so a fixed captioner needs no new
    # model name and nothing downstream sees a second source appear. Written
    # for the wd-tagger channel-order fix (docs/measured/captioners.md § 14d), where every
    # stored row is from an R/B-swapped image.
    #
    # Still resumable, and it has to be: this is a 3.3h pass and "already
    # done" cannot be "has a row" any more. `redo` is that epoch cutoff rather
    # than a bool - a row captioned after it was written by this re-run - so
    # restarting with the same number picks up where the last one died. A
    # cutoff taken from the clock at each start would re-do everything.
    since = redo if redo else 0
    pend = (" AND NOT EXISTS (SELECT 1 FROM captions c"
            " WHERE c.image_id = i.id AND c.model = ? AND c.created_at >= ?)"
            " AND NOT EXISTS (SELECT 1 FROM spool.captions s"
            " WHERE s.image_id = i.id AND s.model = ? AND s.created_at >= ?)")
    rows = db.execute(
        f"SELECT id, COALESCE(clean_path, path) path FROM images i WHERE ({where})"
        + pend + f" ORDER BY {dupes.last()}, {order}"
        + (f" LIMIT {int(limit)}" if limit else ""),
        (backend, since, backend, since),
    ).fetchall()
    if not rows:
        return          # nothing pending: don't pay for loading the model to
                        # find that out. `pad bench` re-runs every captioner
                        # over a set they have all already seen, and Florence-2
                        # loading into a card a running caption job already
                        # fills is an OOM, not a no-op.
    fn = BACKENDS[backend]
    # prepare() is a decode plus a nearest-neighbour upscale per image, and it
    # ran on the thread that was about to sit in model.generate(). Read ahead.
    # The rows ride alongside in a queue rather than a zip(), because the
    # undecodable ones drop out of the stream the backend sees.
    inflight = collections.deque()

    def stream():
        for r, im in zip(rows, tmap(prepare, (r["path"] for r in rows), workers=4)):
            if im is None:
                # the store may be locked by another stage for minutes; a row
                # that fails to be retired just stays pending for the next run
                with contextlib.suppress(sqlite3.OperationalError):
                    ingest.unusable(db, r["id"], "cannot decode")
                continue
            inflight.append(r)
            yield im

    # Written to the spool, never straight to the store: `pad variants` holds
    # the write lock across minutes of computation, and a GPU hour is worth
    # more than a row's timeliness. The captions land in a file nothing else
    # opens, and `drain` moves them over whenever the store is free.
    buf = []
    last = time.time()

    def flush():
        nonlocal last
        commit_retry(db, lambda: db.executemany(
            "INSERT OR REPLACE INTO spool.captions VALUES (?,?,?,?)", buf))
        buf.clear()
        drain()
        last = time.time()

    for text in fn(stream()):
        row = inflight.popleft()
        buf.append((row["id"], backend, text, time.time()))
        # bounded in seconds, not rows: a fixed 20 rows is 100s of joycaption
        # and 0.36s of wd-tagger, and at the tagger's rate the spool write plus
        # drain ran 2.5x a second on the thread the GPU waits on - 52.5 -> 55.0
        # img/s once it stopped (docs/measured/throughput.md § 14h). A crash costs the
        # same COMMIT_EVERY seconds of work whatever the backend.
        if time.time() - last >= COMMIT_EVERY:
            flush()
        yield row["path"], text
    if buf:
        flush()
    drain(block=True)
