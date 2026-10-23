"""Caption ensemble: several VLMs, each keeping its own opinion.

Every backend takes a PIL image and returns free text. Nobody is asked for
structured output — merging into style/perspective/objects happens later, in
attrs.py, over all the descriptions at once.
"""
import base64
import collections
import functools
import contextlib
import io
import itertools
import json
import os
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch
from PIL import Image

from . import dupes, features, ingest, pg, util
from .attrs import LLM, PARALLEL, ask
from .db import commit_retry, connect, utcnow
from .util import tmap

# Read by the chat backends only: Florence-2 is task-token driven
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
# A GIF reaches every model as a montage of its keyframes (clean.montage), and
# a sheet as the grid `split` found, and neither said so: qwen3-vl answered
# "four views of a pixelated character sprite" plus the grid it could see, and
# florence2 miscounts the cells outright ("a set of nine" over 7 and over 11).
# The geometry is known, so it is stated rather than asked, and the question
# becomes the one only the pixels answer: what it is, and what changes.
LAYOUT = {
    "gif": ("This image is an animated GIF shown as {cells} keyframes, laid "
            "out left to right and top to bottom in {rows} rows of {cols}."),
    "sheet": "This image is a sprite sheet: {rows} rows of {cols} cells.",
}
FRAMES = {
    "gif": ("First name what the animation depicts in one short noun phrase, "
            "as concretely as you can, from the first frame. Then, in one "
            "sentence, say what happens across the frames - the motion, action "
            "or change - and give the viewing perspective, the art style and "
            "the dominant colours. Do not count the frames or describe the "
            "grid: that is already known. Do not guess a character where there "
            "is none."),
    "sheet": ("First name what the sheet depicts in one short noun phrase, as "
              "concretely as you can. Then, in one sentence, say how the cells "
              "differ (poses, directions, variants or separate objects) and give "
              "the viewing perspective, the art style and the dominant colours. "
              "Do not count the cells or describe the grid: that is already "
              "known. Do not guess a character where there is none."),
}


def layout(grid):
    """(kind, sentence) for a row's `meta.grid`, or None for a single image.

    `cells` is only written by clean.montage, so it is what tells a GIF from a
    sheet (groups.record_grid writes the rest of the same dict)."""
    if not grid:
        return None
    g = grid if isinstance(grid, dict) else json.loads(grid)
    kind = "gif" if "cells" in g else "sheet"
    return kind, LAYOUT[kind].format(**g)


# prepare() used to drop alpha on every path, so a clear background reached
# the model as whatever RGB sat under it, and 3.7% of captions on mostly-clear
# rows named a black or white one; stated, 0 of 134, for the same subject
# accuracy (+0.003 [-0.022,+0.025]). The drawn size was tried the same way and
# bought nothing (-0.003 [-0.030,+0.025]), so it is not said
# (docs/measured/captioners.md § 14ew, probes/caption_facts.py). `run`
# composites the llama-swap path onto black now (prepare's `bg`), which is
# what makes "it may show as black" true rather than likely.
CLEAR = 0.3
TRANSPARENT = ("Its background is transparent (it may show as black), so do "
               "not describe a background colour.")


# PROMPT opens by telling every row it is pixel art, and qwen3-vl believes it:
# on 385 hand-labelled non-pixel images 80.5% of captions called them pixel
# art ("Pixel art sign reading GAME OVER" over a 3D render). Opening with the
# kind head's answer instead is 24.9%, -0.556 [-0.605,-0.504]; where the head
# is wrong about real pixel art, 24.2% of those captions name another medium.
# It only fires where the head's kind is not pixel art, which on live rows is
# only below P(pixel art) 0.5, and the uniform cards there are 8 of 9 not
# pixel art (lb 0.57) against a 0.30 break-even. Telling it *not* to name the
# medium freed the opening (medium words 0.548 -> 0.314) and bought no subject:
# -0.014 [-0.044,+0.017] (docs/measured/captioners.md § 14ex,
# probes/caption_medium.py).
MEDIUM = {
    "3d render": "A 3D render, shown enlarged",
    "line art or sketch": "Line art or a sketch, shown enlarged",
    "digital painting": "A digital painting, shown enlarged",
    "vector or flat illustration": "A flat vector illustration, shown enlarged",
    "photograph": "A photograph, shown enlarged",
    "screenshot": "A screenshot of a game or program, shown enlarged",
    "user interface or text": "A user interface or text, shown enlarged",
}


def prompt_for(row):
    """The instruction for one row: what is already measured, then the ask."""
    lay = layout(row["grid"])
    bg = f"{TRANSPARENT} " if (row["alpha_ratio"] or 0) > CLEAR else ""
    opening, ask = PROMPT.split(". ", 1)
    opening = MEDIUM.get(row.get("kind"), opening)
    if lay:
        return f"{lay[1]} {bg}{opening}. {FRAMES[lay[0]]}"
    return f"{bg}{opening}. {ask}"
LLM_MAX_PX = 768      # vision tokens scale with the image; see llamaswap()
COMMIT_EVERY = 10.0     # seconds of captioning a crash may cost
MIN_PX = 384          # VLM vision encoders see mush below this
MAX_PX = 2048         # ...and nothing above this survives the 384px resize
DEVICE = util.device(fallback=False)
_loaded = {}


def prepare(path, bg=False):
    """Nearest-neighbour upscale, so a 24x24 sprite stays crisp squares.
    `path` may be an image already in memory (`objects.compose`'s).

    `bg` composites onto black (`features.on_black`) rather than dropping
    alpha. Off by default because `embed` reads this and its stored vectors
    were written from `convert("RGB")` (§ 14eo); a caption is not a stored
    vector, so the llama-swap path takes it - 17.8% of captioned scene rows
    have transparency, and `convert("RGB")` shows the model the junk under
    alpha=0 that 5.5% of files carry, and every glow at full strength.

    None for a file that will not decode: like the embed stage, one bad file
    must lose only itself, not the chunk and every stage below this one.
    """
    try:
        im = path.copy() if isinstance(path, Image.Image) else Image.open(path)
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
        im = features.on_black(im) if bg else im.convert("RGB")
    except Exception:
        return None
    k = max(1, -(-MIN_PX // max(im.size)))  # ceil
    return im.resize((im.width * k, im.height * k), Image.NEAREST) if k > 1 else im


def cap(im):
    """`im` at most LLM_MAX_PX on its long side, for the VLMs.

    BICUBIC, not prepare()'s NEAREST: this is the model's last approach to its
    own input, and qwen3-vl's own resize is bicubic (llama.cpp-head's clip.cpp,
    PROJECTOR_TYPE_QWEN3VL). NEAREST at 768/1000 drops every fourth row and
    column and leaves the rest uneven, and 11.5% of captioned scene rows are
    over 768 after `clean` (1,000-row sample, 2026-10-22) - the rule § 14eo
    set for SigLIP, applied to the other encoder.
    """
    if max(im.size) <= LLM_MAX_PX:
        return im
    im = im.copy()
    im.thumbnail((LLM_MAX_PX, LLM_MAX_PX), Image.BICUBIC)
    return im


def _load(name, loader):
    if name not in _loaded:
        _loaded.clear()  # 12GB of VRAM holds exactly one of these
        torch.cuda.empty_cache()
        _loaded[name] = loader()
    return _loaded[name]


def llamaswap(images, model="qwen3-vl", prompt=PROMPT, host=LLM, max_new=160, workers=None,
              soft=False):
    """The llama.cpp GGUF endpoint attrs already talks to, used as a captioner.

    Same weights as the ollama backend it replaced and 25x its rate: 0.4s an
    image against ~10s, because llama-swap keeps the model resident with the
    vision tower on the GPU. The 2026-09-01 bench that rejected qwen3-vl:8b measured
    the ollama path at Q4_K_M and is not evidence about this one.
    `ask` turns thinking off, or Qwen spends the whole budget thinking and
    returns an empty string with no error - which looks exactly like a working run.

    Six requests in flight, not one: measured on 32 pxart images, 46.3 img/min
    at 1, 70.3 at 2, 105.6 at 4 - 2.3x, and it turns the pxart slice from ~1.9h
    into ~50m and reddit:PixelArt from ~108h into ~40h. The ceiling is
    llama-swap's `concurrencyLimit` on this model, which 429s the surplus in
    5ms rather than queueing it, so this constant and that number move together
    and neither may lead. It *is* `attrs.PARALLEL`, and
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
        # run() hangs each row's own prompt on its image (prompt_for); a
        # probe's images carry none and keep the prompt they were given
        p = im.info.get("prompt", prompt)
        # 768, not prepare()'s 2048: this model's vision tokens scale with the
        # image, and on the 80 labelled reddit:PixelArt rows (a third of them
        # wider than 768) capping here is 87.3 -> 132.1 img/min for the same
        # subject accuracy, 0.444 either way. 512 is faster still and does lose
        # it (0.389), so this is the knee, not the floor. Capped here rather
        # than in prepare() because MAX_PX feeds every backend, and florence2's
        # 694k captions were written at the old size.
        im = cap(im)
        buf = io.BytesIO()
        im.save(buf, format="PNG")
        url = "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()
        try:
            return ask([{"type": "text", "text": p},
                        {"type": "image_url", "image_url": {"url": url}}],
                       model, host, schema=None, max_tokens=max_new).strip()
        except Exception:                            # noqa: BLE001 - `run` counts them
            # only for the stage (`run`): tmap re-raises in the consumer and
            # would abandon the chunk for one bad row. A probe keeps the raise,
            # because an outage that reads as empty captions is a working run.
            if not soft:
                raise
            return None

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

    for x, n in tmap(prep, map(list, itertools.batched(images, batch)), workers=3):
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
# /home/juli/llm/llama-swap.yaml: that config serves three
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


def minicpm(images, prompt=PROMPT, repo="openbmb/MiniCPM-V-4.7-1B", mode="16x"):
    """MiniCPM-V 4.7: SigLIP2 tower + Qwen3.5 decoder, transformers >= 5.18.

    Its own function rather than _hf_chat because `downsample_mode` has to
    reach both the template (placeholder count) and generate (the encoder),
    and because it reads each row's prompt_for() the way llamaswap does -
    _hf_chat sends every row the bare PROMPT, so a GIF montage would be asked
    as a still and the comparison with qwen3-vl would not be like for like.
    Runs in `.venv-mcpv` (the main venv's transformers is 5.17).
    """
    from transformers import AutoModelForImageTextToText, AutoProcessor
    model, proc = _load(repo, lambda: (
        AutoModelForImageTextToText.from_pretrained(
            repo, dtype=torch.bfloat16, device_map=DEVICE).eval(),
        AutoProcessor.from_pretrained(repo)))
    for im in images:
        p = im.info.get("prompt", prompt)
        # the same 768 ceiling llamaswap applies, so both models see one image
        im = cap(im)
        msgs = [{"role": "user", "content": [{"type": "image", "image": im},
                                             {"type": "text", "text": p}]}]
        b = proc.apply_chat_template(msgs, tokenize=True, add_generation_prompt=True,
                                     return_dict=True, return_tensors="pt",
                                     downsample_mode=mode, enable_thinking=False
                                     ).to(model.device)
        with torch.inference_mode():
            out = model.generate(**b, downsample_mode=mode, max_new_tokens=160,
                                 do_sample=False)
        yield proc.decode(out[0, b["input_ids"].shape[1]:], skip_special_tokens=True).strip()


def internvl(images, prompt=PROMPT):
    yield from _hf_chat("OpenGVLab/InternVL3_5-8B-HF", images, prompt)


def joycaption(images, prompt=PROMPT):
    # quantised here rather than pulled pre-quantised: the community NF4 repos
    # quantise the vision tower too, and that checkpoint cannot run at all.
    yield from _hf_chat("fancyfeast/llama-joycaption-beta-one-hf-llava",
                        images, prompt)


FLORENCE_MB = ((16, 9000), (8, 5200), (4, 0))


def florence(images, task="<MORE_DETAILED_CAPTION>", batch=None):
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

    # The batch is what the card has room for, read once per call: 16 peaks at
    # 8.8 GB reserved for 11.4 img/s, 8 at 5.1 GB for 10.0 and 4 at 3.2 GB for
    # 7.4 (640 rows each, card 93/93/85%) - so beside a stranger's 6 GB this
    # stage runs at two thirds of its rate where it used to wait at none of it
    # (§ 14hp). pipeline.VRAM_MB carried the smallest of the three while florence2
    # was a stage.
    batch = batch or next(b for b, mb in FLORENCE_MB if util.vram_mb() >= mb)
    for chunk, b in tmap(prep, map(list, itertools.batched(images, batch)), workers=2):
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
    "qwen3-vl": llamaswap,
    "wd-tagger": tagger,
    "florence2": florence,
    "internvl3.5-8b": internvl,
    "joycaption": joycaption,
    "eagle2.5-8b": eagle,
    "minicpm-v4.7-1b": minicpm,
    "minicpm-v4.7-1b-4x": lambda ims, **kw: minicpm(ims, mode="4x", **kw),
    # slot 4/5 challengers, each served on CHALLENGER by name
    "qwen3.8-27b": lambda ims, **kw: gguf(ims, "qwen3.8-27b", **kw),
    "spark-x2.5-4b": lambda ims, **kw: gguf(ims, "spark-x2.5-4b", **kw),
    "minicpm-v4.7-35b": lambda ims, **kw: gguf(ims, "minicpm-v4.7-35b", **kw),
    "minicpm-v4.7-1b-q8": lambda ims, **kw: gguf(ims, "minicpm-v4.7-1b-q8", **kw),
}


# `spool` was here, and the whole of what it was for is gone. The captioner is
# the one stage whose work is worth more than the write it ends in - an image
# is ~1.2s of card - and under SQLite `pad variants` held the store's *file*
# write lock across minutes of computation, so a pass that wrote straight to
# `captions` sat asleep in `commit_retry` with the GPU idle: 25 minutes of it
# on 2026-09-03, and two deaths before that. The answer was a second sqlite
# file nothing else opened, ATTACHed, drained into the store whenever it
# happened to be free.
#
# Postgres has readers and writers that do not block each other and row-level
# locks where it does, so the second file, the drain, the best-effort
# `busy_timeout=200` and the "a spooled caption counts as done" clause in the
# pending set are all answers to a question nobody asks any more.


def run(db, backend, limit=None, where="true", order="i.id",
        redo=None):
    """Caption every image this backend hasn't seen yet. Resumable.

    The heavy VLMs cost ~5s an image against Florence's ~0.1s, so they will
    never finish a corpus this size: `order` decides what they do get to. The
    default is by id; the pipeline sends them at images with no title or
    description first, because those are the ones with no better source than a
    model in the first place.
    """
    # `redo` re-captions rows this backend has already answered, overwriting
    # them: the writes upsert, so a fixed captioner needs no new
    # model name and nothing downstream sees a second source appear. Written
    # for the wd-tagger channel-order fix (docs/measured/captioners.md § 14d), where every
    # stored row is from an R/B-swapped image.
    #
    # Still resumable, and it has to be: this is a 3.3h pass and "already
    # done" cannot be "has a row" any more. `redo` is that epoch cutoff rather
    # than a bool - a row captioned after it was written by this re-run - so
    # restarting with the same number picks up where the last one died. A
    # cutoff taken from the clock at each start would re-do everything.
    # `redo` overrides the stamp: under it "already done" cannot be "has no
    # stamp", so the epoch cutoff asks `captions` directly. Without it the
    # pending set is the stage's own column and `where` already carries it.
    pend, args = "", ()
    if redo:
        pend = (" AND NOT EXISTS (SELECT 1 FROM captions c"
                " WHERE c.image_id = i.id AND c.model = ? AND c.created_at >= ?)")
        args = (backend, _at(redo))
    # the halves repeat `pend`'s placeholders, so its args go in twice
    rows = db.execute(dupes.first(
        "SELECT id, COALESCE(clean_path, path) path, alpha_ratio, (SELECT s.meta->'grid'"
        " FROM image_side s WHERE s.image_id = i.id) grid, (SELECT f.value FROM"
        " image_facts f WHERE f.image_id = i.id AND f.attr = 'medium:kind'"
        " AND f.source = 'probe:siglip2') kind FROM images i",
        f"({where})" + pend, limit, order=order),
        args * 2 if limit else args).fetchall()
    # ...and end the transaction that select opened: the writes below are on a
    # connection of their own, so nothing else would until the pass is over
    db.commit()
    if not rows:
        return          # nothing pending: don't pay for loading the model to
                        # find that out. `pad bench` re-runs every captioner
                        # over a set they have all already seen, and Florence-2
                        # loading into a card a running caption job already
                        # fills is an OOM, not a no-op.
    fn, prep = BACKENDS[backend], prepare
    if fn is llamaswap:
        fn, prep = functools.partial(llamaswap, soft=True), functools.partial(prepare, bg=True)
    # prepare() is a decode plus a nearest-neighbour upscale per image, and it
    # ran on the thread that was about to sit in model.generate(). Read ahead.
    # The rows ride alongside in a queue rather than a zip(), because the
    # undecodable ones drop out of the stream the backend sees.
    inflight = collections.deque()

    def stream():
        # 64 decoded ahead, not 8: the tagger pulls a batch of 32 on the thread
        # that is about to run the forward, and with 8 ready it waited there
        # for the other 24 - 55.1 img/s and the card at 89% against 59.6 and
        # 98% (probes/wd_split.py, § 14hq). At MAX_PX that is 0.8 GB at worst.
        for r, im in zip(rows, tmap(prep, (r["path"] for r in rows), workers=4, ahead=16)):
            if im is None:
                # the store may be locked by another stage for minutes; a row
                # that fails to be retired just stays pending for the next run
                ingest.unusable(db, r["id"], "cannot decode")
                continue
            inflight.append(r)
            im.info["prompt"] = prompt_for(r)
            yield im

    buf = []
    last = time.time()
    # The write goes to a thread with its own connection. It is server time -
    # an upsert and a non-HOT update of `images` per row, 2.2ms each - and on
    # this thread it was 9.0s of an 86.1s wd-tagger run with the card waiting
    # (§ 14hq). One worker, so batches land in order, and the next flush waits
    # for the last: a crash still costs at most two COMMIT_EVERY of work.
    # ponytail: connect() is the default store; pass the url if a caller ever
    # captions another one.
    wdb, sent = connect(), None

    def flush():
        nonlocal last, sent
        if sent:
            sent.result()
        batch = buf[:]
        buf.clear()
        sent = writer.submit(commit_retry, wdb, lambda: _write(wdb, backend, batch))
        last = time.time()

    with contextlib.closing(wdb), ThreadPoolExecutor(1) as writer:
        fails = 0
        for text in fn(stream()):
            row = inflight.popleft()
            if not text:
                # a failed or empty answer is left pending, as `attrs` leaves
                # its own; eight in a row is the endpoint, not the rows
                # (pipeline._drain has the nine hours that rule cost)
                fails += 1
                if fails >= 8:
                    raise RuntimeError(f"{backend}: {fails} rows failed in a row")
                continue
            fails = 0
            buf.append((row["id"], text))
            # bounded in seconds, not rows: a fixed 20 rows is 100s of
            # joycaption and 0.36s of wd-tagger, and at the tagger's rate the
            # write ran 2.5x a second on the thread the GPU waits on - 52.5 ->
            # 55.0 img/s once it stopped (docs/measured/throughput.md § 14h).
            # A crash costs the same COMMIT_EVERY seconds whatever the backend.
            if time.time() - last >= COMMIT_EVERY:
                flush()
            yield row["path"], text
        if buf:
            flush()
        # raise here what the writer raised, before the caller counts the rows
        if sent:
            sent.result()


# Which core stamp a backend writes. A captioner with no column here is a
# deliberate pass (`pad caption joycaption --limit n`), not a stage, and a row
# it captions does not stop pending for one that is.
STAMP = {"florence2": "cap_florence2_at", "wd-tagger": "cap_wd_at", "qwen3-vl": "cap_qwen_at"}


def _at(epoch):
    import datetime
    return datetime.datetime.fromtimestamp(epoch, datetime.UTC)


def _write(db, backend, buf):
    """One batch of captions, with the stamps they imply."""
    now = utcnow()
    db.executemany(pg.CAPTION, [(i, backend, t, now) for i, t in buf])
    # the stage stamp, and `aligned_at` off: a new caption is a new source for
    # `align` to score (see align.UNSCORED). Both in this transaction.
    if col := STAMP.get(backend):
        db.executemany(f"UPDATE images SET {col} = ?, aligned_at = NULL"
                       f" WHERE id = ?", [(now, i) for i, _ in buf])
    if backend == "wd-tagger":
        ingest.sync_tags(db, [i for i, _ in buf])
    return len(buf)
