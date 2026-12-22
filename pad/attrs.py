"""Merge the caption ensemble into structured facets.

Rather than forcing four different VLMs to emit matching JSON, every captioner
writes free text and one text model reconciles them here, with the
deterministic features (size, colour count, palette) supplied as ground truth
it is not allowed to contradict.
"""
import contextlib
import json
import os
import urllib.request

from . import dupes, util, variants
from .align import GATE
from .db import utcnow

# The coarse class the curriculum in docs/generation.md turns on. `style` stays
# free text next to it: "8-bit RPG sprite" is the useful description and this is
# the handle you can GROUP BY. Its whole point is being allowed to say the image
# is not pixel art - a 7016px hand-drawn concept sheet was tagged "pixel art
# sprite sheet", and that is a poisoned conditioning value, not a bad caption.
# `screenshot` and `user interface or text` are the two classes the honest-
# negative scrape actually turned up that this list could not name (§ 4e): game
# and engine grabs, and pages of UI, code or text. They were landing on
# "digital painting", which is the value 629 of 894 faceted rows carry.
MEDIA = ["pixel art", "digital painting", "vector or flat illustration",
         "line art or sketch", "3d render", "photograph", "screenshot",
         "user interface or text", "unclear"]
# What a person means by each value, shown beside the chips in /label. The
# medium kind exists to condition style transfer in the generator, so a label
# names how the pixels *look*, not the tool that made them - and a flaw in real
# pixel art (mixed pixel sizes, a stray gradient) is a quality question for the
# suspects deck, not a different medium. The hard cases are the ones that came
# up while labelling; add to them rather than deciding the same one twice.
MEDIA_MEANS = {
    "pixel art": ("a visible, deliberate grid of hand-placed pixels",
                  "sprites, tilesets, pixel fonts, a pixel-art game's screenshot, "
                  "an Aseprite canvas that fills the frame, pixel art with a smooth "
                  "text overlay, isometric pixel art that looks 3D, mixed-resolution "
                  "pixel art (bad, but pixel art)"),
    "digital painting": ("painted look: soft brushes, blending, rendered light",
                         "concept art, painted or shaded anime illustration, scanned "
                         "oil or watercolour, AI 'pixel style' with no consistent grid, "
                         "noise or shader textures"),
    "vector or flat illustration": ("clean smooth edges and flat fills, little shading",
                                    "logos, smooth icons and emoji, flat mobile-game "
                                    "assets, infographic-style art"),
    "line art or sketch": ("lines carry the drawing, little or no fill",
                           "pencil or ink sketches, lineart, doodles, a lightly "
                           "coloured sketch, hand-drawn maps"),
    "3d render": ("rendered 3D geometry, outside a program window",
                  "clay or plain-white renders, wireframe or subdivision shots "
                  "cropped to the model, low-poly, voxel (MagicaVoxel) renders, "
                  "turnarounds"),
    "photograph": ("taken by a camera",
                   "photos of perler beads, cross-stitch or a screen, a tattoo, "
                   "a pixelated photo (the filter does not change the medium)"),
    "screenshot": ("a capture of a non-pixel-art game or program showing a scene",
                   "3D or painted game footage with its HUD, a low-res or "
                   "pixel-shaded 3D game, a Blender/Unity viewport with its panels, "
                   "a level editor"),
    "user interface or text": ("interface, text or data is the content",
                               "code and IDEs, node graphs, menus, forms, web pages, "
                               "tweets and patch notes, charts, ASCII art"),
    "unclear": ("the medium cannot be told",
                "too small or cropped to judge, a collage with no dominant part"),
}
CAPTION_SCHEMA = {
    "type": "object",
    "properties": {"caption": {"type": "string"}},
    "required": ["caption"],
}

# `SCHEMA` - the ten-field one - went with FIELDS_FULL. `ask()` defaults to
# CAPTION_SCHEMA now, which is what every caller was already passing.


# The sources are listed most-trustworthy first and the model is told to
# resolve disagreements in that order. Which order depends on the artist's
# align score, because "the artist is right" turns out to be false on average:
# on the hand-labelled subjects the artist's own words name the subject 0.233
# of the time, against qwen3-vl's 0.368 and florence2's 0.302 on the same rows.
# It is only true of the artist text that matches the image - hence
# ARTIST_GATE below - and it remains true that Florence-2 hallucinates subjects
# for small sprites, which is why the captioners are ranked among themselves.
# Below this align score the artist's own words are no better than a coin
# toss about the subject, and the models beat them. Measured on the
# hand-labelled subjects (docs/measured/captioners.md § 2f): the artist names the subject
# 0.379 [0.276, 0.483] at or above 0.10 and 0.132 [0.057, 0.226] below, a
# difference of +0.247 [+0.107, +0.377]. Deliberately not align.GATE (0.068),
# which does not separate this question at all - 0.132 against 0.133 across it.
# The artist is demoted, never dropped: a 64-token text tower cannot tell a
# terse-but-correct title from a misleading one, and *Candle in the Clouds* is
# the failure in both directions.
# 0.148 is `emb_pixel`'s text tower, which is what `align` writes since the
# migration; on base SigLIP2 the same balanced-accuracy sweep put the optimum
# at 0.0968 and the gate separated much worse (balanced accuracy 0.578 against
# 0.659, docs/measured/embedder.md § 4c). Each is confirmed twice - by the sweep and by
# § 2f's bands. The number only means anything against the tower align.MODEL
# names, so the two move together.
ARTIST_GATE = 0.148

ARTIST_FIRST = """1. What the artist said (title/description). It names what the image actually
   depicts. If it names a subject and a model names a different one, THE
   ARTIST IS RIGHT AND THE MODEL IS WRONG: describe the artist's subject, in
   the artist's words, and drop the model's. It is often terse or jokey and
   sometimes says nothing about the image at all - only then ignore it.
   Several models agreeing with each other does not outrank it. They share a
   vision encoder's failures and go wrong together: a 24x24 candle flame whose
   source called it "candle flame flicker" was written up as "a white hand
   with a yellow star" because two captioners said so and the artist's three
   words looked thin beside their fluent paragraphs. Three words from the
   artist beat three paragraphs from the models."""

ARTIST_LAST = """1. The models below. What the artist said has been scored against this image
   and does not match it: it is a devlog line, a pack name, a joke, or it is
   about a different picture. Use it only for a detail no model mentions, and
   never let it override a subject a model names."""

# Every literal first, every interpolation after, so consecutive prompts share
# a long prefix and llama.cpp's slot skips its prefill: 762 -> 502 prompt tokens
# a call, 126.5 -> 141.3 calls/min, and subj@12 +0.023 [+0.006, +0.042] on 648
# hand-written subjects rather than the cost the reorder was expected to carry
# (docs/measured/throughput.md § 14dj, probes/attrs_arms.py keeps the old text).
PROMPT = """Several sources describe the same pixel art image and they
disagree. Resolve every disagreement by trusting them in the order given below.

Describe only what the sources support: never invent a detail of your own, and
never state what the image does *not* contain.

Commit to a subject. The sources will disagree about what the image depicts -
that is why they are ranked. Take the subject named by the highest-ranked
source that names one, and write it as a plain statement. Do NOT retreat to "two shapes",
"an abstract arrangement" or "several objects" merely because the sources
disagree: a named subject that turns out wrong is more useful than a
description of coloured rectangles, which is true of every image here. Only if
no source names any subject at all should you describe shapes and colours.

The measured facts below are authoritative: never contradict them.

Write the caption as a plain description of the image: never mention the
sources, the artist or this instruction, and never quote a hex colour code.

Not everything here is pixel art. The corpus holds digital paintings, vector
illustration, sketches and screenshots too, and they are wanted as themselves.
Say what the image actually is, never "pixel art" by default.

{fields}

The trust order:

{artist_rule}
{sources}

Measured facts:
{facts}

What the artist said:
{source}

Model descriptions, most trustworthy first:
{captions}
"""

# What the merge is asked to return.
#
# FIELDS_FULL was here: ten fields, of which `time_of_day` came back "not
# applicable" 98% of the time, `setting` "no setting - isolated subject" 97%,
# `medium` "digital painting" 99.1%, and `style` eleven synonyms whose every
# discriminative word is already in wd-tagger's tags. Only `perspective`
# carried anything a free instrument could not reproduce
# (docs/measured/captioners.md § 12d), and nothing there had ever been scored
# against a human because there was no answer key to score it against.
#
# It had been paused since § 12d and is deleted with the ten columns it wrote
# (redesign § 8): 1,991 rows of 6,716,808, 0.03%. Those 1,991 are not dropped -
# the ETL carried them into `image_facts` as 19,910 rows with `source='attrs'`,
# and `image_facets` reads them there - so reviving this half later is a write
# to an existing table rather than a migration, and the prompt is in git.
#
# What runs is the caption, which is the half that is *measured* to be worth
# its call - +0.111 [+0.065, +0.155] on tier-0 rows (§ 12b). Mood, setting and
# time of day are not dropped so much as moved into the sentence, where they
# cost nothing and apply only when they apply, instead of making 97% of the
# corpus say "not applicable".
FIELDS_CAPTION = """Return JSON:
- `caption` - two or three sentences describing the image, the reconciled
  description. Say what the image is of and what kind of thing it is; if the
  image has a setting, a time of day or a mood, they belong in this sentence
  rather than in a field of their own."""


# What each captioner is, and how far to trust it. The order is measured, not
# assumed - `pad bench caption` scores every one of these against sprites whose
# subject is known, and on this corpus the 0.77B specialist beats the quantised
# 8B generalist at naming what a sprite is. Every model here still invents a
# subject for a small enough sprite; the artist's words above them are the only
# source that does not.
DESCRIBERS = {
    "dataset": "the caption the source dataset shipped with the image.",
    "qwen3-vl": ("a vision-language model run locally on the whole image. The"
                 " most accurate of these at naming a subject - it names it"
                 " 0.389 of the time against florence2's 0.299 on hand-labelled"
                 " sprites - and it says so in few words."),
    "florence2": ("a small, fast captioner, and the one nearly every image here"
                  " has. Fluent, and it invents: it describes a sheet of"
                  " several sprites as if it were one of them, and it will"
                  " write a confident paragraph about a shape it cannot read."),
    "joycaption": ("a captioner trained on digital art and illustration. Good on"
                   " style, materials and composition; as likely as any to name"
                   " the wrong subject outright."),
    "qwen3-vl:8b": ("a general vision-language model. Fluent and detailed, and"
                    " the least reliable here about what the image depicts: it"
                    " reads abstract shapes as characters."),
    "neighbours": ("not a look at this image at all: the keywords several"
                   " different artists independently used for the images"
                   " nearest to it in embedding space. It is right about the"
                   " *kind* of thing pictured when the captioners are inventing,"
                   " and it knows nothing about this image's own colours,"
                   " layout or detail. Take a subject from it only where the"
                   " captioners disagree with each other or with the artist."),
    "wd-tagger": ("an illustration tagger, not a describer: a list of tags with"
                  " nothing joining them. It only names what it recognises, so"
                  " what it does say is worth more than how little it says."),
}
# The order flips with size, and that is measured, not assumed: on 16-32px game
# sprites florence2 names the subject right more often than joycaption (0.435 vs
# 0.442 family, 0.221 vs 0.175 exact), and on the 128x128 LPC characters
# joycaption wins (0.313 vs 0.287). A small model reads a small sprite; a big
# one has something to look at once there is detail to see.
# `neighbours` sits under the dataset's own caption and over every model:
# human-written, but written about other pictures. neighbors.py only ever
# writes one where align says no source of this image is grounded, so where
# it appears at all the models below it have already been caught inventing.
# Trust order for the merge, re-measured 2026-09-02 on the 809 hand-labelled
# subjects (docs/measured/captioners.md § 2d), subj@12 with a bootstrap over images:
#
#              <32px drawn (n=382)   >=32px drawn (n=427)
#   qwen3-vl   0.280                 0.487
#   florence2  0.264                 0.330
#   joycaption 0.147                 0.398
#   wd-tagger  0.065                 0.185
#
# The size condition is real at both ends and this is the first measurement
# that says so: joycaption - florence2 is -0.118 [-0.165, -0.071] below 32px
# and +0.068 [+0.023, +0.115] above it. It was set on margins of 0.007 and
# 0.026 against an eval set that could only resolve 0.057.
SMALL_FIRST = ["dataset", "neighbours", "qwen3-vl", "florence2", "wd-tagger",
               "joycaption", "qwen3-vl:8b"]
BIG_FIRST = ["dataset", "neighbours", "qwen3-vl", "joycaption", "florence2",
             "qwen3-vl:8b", "wd-tagger"]

# what a source dataset calls the artist's own words, across the sources here
SOURCE_FIELDS = ("title", "description", "selftext", "alt", "caption",
                 "caption_normalized", "tags", "flair")
def rank(drawn_px):
    """The captioners in descending trust for a sprite this many pixels across."""
    return SMALL_FIRST if drawn_px < 32 else BIG_FIRST


NOTHING = "(nothing - this source carried no title or description)"


# The prompt labels each field with its key so the model can tell a title from
# a tag list. `caption_normalized` is pixelgpt's schema, not a word a human
# wrote, and focus() stored the label along with the text - 19,969 rows read
# `caption_normalized: seed pod line up`. Harmless in the prompt, wrong for
# anything that reads artist_text as text.
FIELD_LABEL = {"caption_normalized": "caption", "selftext": "description",
               "alt": "description", "flair": "tags"}


def raw_text(meta):
    """Everything the source dataset kept of the artist's own words, once each.

    A field whose value repeats one already taken is dropped. Most scrapers
    stamp `description` with the `title` verbatim - 68% of the focus queue on
    2026-09-02 - and the second copy carries nothing the first did not.

    It also crashes the server. Two near-identical long lines in one prompt
    abort llama.cpp with `CUDA error: an illegal memory access` during prompt
    processing, reproducibly and regardless of flash-attn, KV quantisation, the
    mmproj, the MoE split, context size or `-np`; cutting one word from the
    second copy is enough to make the same prompt answer normally. That is an
    upstream bug (docs/measured/throughput.md § 7) and this is not the fix for it, but the
    de-duplication is right on its own terms and it is what took `focus` from
    crashing on two rows in three to running.
    """
    # jsonb: psycopg hands back a dict. A caller that still passes text (the
    # gt tree's sidecar) gets parsed, so both doors work.
    d = json.loads(meta) if isinstance(meta, str) else (meta or {})
    out, seen = [], set()
    for k in SOURCE_FIELDS:
        v = str(d.get(k) or "").strip()
        if not v or v in ("[]", "None") or v.casefold() in seen:
            continue
        seen.add(v.casefold())
        out.append(f"{FIELD_LABEL.get(k, k)}: {v}")
    return "\n".join(out)


LABELS = set(FIELD_LABEL.values()) | set(SOURCE_FIELDS)


def unlabel(text):
    """Strip raw_text()'s field labels back off.

    The labels exist so the merge prompt can tell a title from a tag list.
    `artist_text` is supposed to be the artist's words and nothing else, and
    focus() returns short text verbatim - so 5,782 rows read `title: Pixel Art
    - Sky TV` and 201 carried two or three labels at once. Entry 10 fixed the
    label pixelgpt used; this is the same bug for every other source.
    """
    out = []
    for line in text.splitlines():
        k, _, v = line.partition(": ")
        out.append(v if k in LABELS and v.strip() else line)
    return "\n".join(out)


def source_text(row):
    """What to put in the prompt's highest-trust slot.

    `artist_text` (written by focus() below) wins where it exists: it is the
    same words with the devlog around them removed. "" is a real answer there -
    the post said nothing about the picture - and is not the same as NULL,
    which only means focus() has not reached this row yet.
    """
    if row is None:                       # blind mode: hide the artist entirely
        return NOTHING
    focused = row["artist_text"]
    return (focused if focused is not None else raw_text(row["meta"])) or NOTHING


# llama-swap in front of llama.cpp, OpenAI-compatible. "qwen-heavy"
# (Qwen3.8-27B) is also served there and is deliberately not the default.
LLM = os.environ.get("PAD_LLM", "http://127.0.0.1:8090/v1")
# The captioner's model, not a 35B: `qwen-daily` kept the expert FFNs in system
# RAM (--n-cpu-moe 36) and prefilled this 1290-token prompt at 345 tok/s, where
# a model that fits the card prefills at 3949 - **6.79 against 62.25 calls/min**
# end to end, and subj@12 0.434 against 0.463 on 400 hand-labelled rows, i.e. no
# accuracy paid for 9.2x (docs/measured/throughput.md § 14g). It is also the model
# `caption` already has resident, so the pipeline stops swapping 26GB and 9GB in
# and out of the card every time it alternates lanes; `focus` below reads this
# same constant, which is why artist-focus moved with it.
MODEL = os.environ.get("PAD_LLM_MODEL", "qwen3-vl")
# In-flight requests. SIX, matched to `-np 6` and `concurrencyLimit: 6` on the
# llama-swap entry - llama-swap 429s the surplus in 5ms instead of queueing it,
# so this must never exceed it. 19.6 calls/min at one request in flight, 53.6 at
# four, 62.3 here; per-slot decode falls 50 -> 38 -> 33 tok/s over that, so most
# of the aggregate is already collected by six.
#
# Six and not eight, and the reason is not this stage. `-np 8` ran 480 rows of
# text here without complaint and then **segfaulted the server** the moment the
# captioner sent it an image - same entry, same process, because `attrs` and
# `caption` deliberately share one resident model. Six survives a 1500-image
# soak. The boundary is somewhere between the two and is not simply VRAM: 8
# crashed at 11617 MiB and 6 is stable at 11572 (docs/measured/throughput.md § 14g).
PARALLEL = int(os.environ.get("PAD_LLM_PARALLEL", 6))


def unload(host=LLM):
    """Ask llama-swap to evict the merge model.

    It holds ~9GB until its own idle timeout, and the stage after this one
    wants the card. The pipeline survives that by waiting (pipeline.fits),
    which is five minutes of nothing per attrs chunk.
    """
    with contextlib.suppress(Exception):
        urllib.request.urlopen(host.removesuffix("/v1") + "/unload", timeout=30).read()


def resident(model=MODEL, host=LLM):
    """Does llama-swap have the model up already? False if it cannot say.

    The scheduler's own flag dies with the process and the 9 GB does not: a
    restarted pipeline read its own model as a stranger's card.
    """
    try:
        with urllib.request.urlopen(host.removesuffix("/v1") + "/running", timeout=5) as r:
            return any(m.get("model") == model for m in json.load(r)["running"])
    except Exception:
        return False


def ask(prompt, model=MODEL, host=LLM, schema=CAPTION_SCHEMA, max_tokens=600, think=False, temperature=0):
    """One chat completion. `prompt` is a string, a list of OpenAI content
    parts when an image rides along (`caption.llamaswap`), or a whole list of
    messages when the model is handed its own answer back
    (`probes/caption_grounded.py`). With a `schema` the answer is constrained
    to it and comes back parsed. `think` leaves the reasoning on, and
    `max_tokens` then has to pay for it too."""
    turns = prompt if isinstance(prompt, list) and prompt and "role" in prompt[0] \
        else [{"role": "user", "content": prompt}]
    body = json.dumps({
        "model": model, "messages": turns,
        "temperature": temperature, "max_tokens": max_tokens,
        # Qwen3.6 reasons by default and spends the whole token budget doing it
        # before it writes a character of the answer - 39s and an empty result.
        "chat_template_kwargs": {"enable_thinking": think},
        # the same switch again, spelled ollama's way: it ignores
        # chat_template_kwargs (and its own `think: false`, over the OpenAI
        # route), so qwen3:4b reasons for the whole 600 tokens and returns
        # content="" with the answer in a `reasoning` field. llama.cpp ignores
        # the unknown key, so one body serves both endpoints.
        **({} if think else {"reasoning_effort": "none"}),
        **({"response_format": {"type": "json_schema",
                                "json_schema": {"name": "facets", "schema": schema}}}
           if schema else {}),
    }).encode()
    # PAD_LLM_KEY: llama-swap wants no key, Strata (:8085) refuses without one
    key = os.environ.get("PAD_LLM_KEY")
    req = urllib.request.Request(f"{host}/chat/completions", body,
                                 {"Content-Type": "application/json", **({"Authorization": f"Bearer {key}"} if key else {})})
    out = json.loads(util.urlopen_retry(req))["choices"][0]["message"]["content"]
    return json.loads(out) if schema else out




# Below this, the text is a title and already is what it says. Distilling
# "Goblin warrior sprite" costs a call to be told "Goblin warrior sprite", and
# risks the paraphrase drifting off the artist's own nouns, which are the whole
# reason this slot outranks four vision models.
FOCUS_MIN = 120

# Above this, the text is spam and only its head can be about the picture. The
# whole of it went to the model until 2026-10-19, and the stage stalled: under
# the gate and scene order the first pending texts were 62k chars of "NYAN",
# 101k of pi and 122k of "#challenge" (25k-102k tokens against a 12,288 context),
# each a 400 that left its row pending, so every chunk died on the same eight.
# The bound is the slot, not the context: `-c 12288 --kv-unified -np 6` is one
# pool for six requests, ~2,048 tokens each when all are busy, and 4,000 chars
# ran out of it mid-answer ("Context size has been exceeded", a 500). Digits and
# CJK tokenise at one char a token, so a char cap is a token cap only at 1:1:
# 356 prompt + 1,400 text + 200 answer fits. It cuts 0.65% of the texts asked,
# keeping their head (p99 1,164 chars, 618 of a 0.5% sample).
FOCUS_MAX = 1400

# Extraction, never description. Two opposite failures, both measured on a
# 30-row sample of reddit posts:
#   - asked to "describe the artwork" from a devlog that never mentions it, the
#     model writes "a roguelike combat scene" out of the only nouns available,
#     and that fabrication lands in the slot attrs trusts above every captioner;
#   - told to drop everything about their game, it drops the whole text as soon
#     as a game is mentioned - 26 of 30 came back NONE, including "Nissan
#     HardBody Trophy Truck" and "the test greenhouse scene".
# The examples are what holds both ends: prose rules alone got one or the other.
FOCUS_PROMPT = """An artist posted a piece of pixel art with this text. Write
the part of it that describes the picture, and drop the rest.

Keep: the subject - the characters, creatures, objects, vehicles, scenery or UI
shown - the setting, and the colours, palette, style, resolution or animation.

Drop: the name of their game or studio, the engine, the platform, prices,
release dates, links, wishlists, follower counts, how long it took, whether it
is their first attempt, and any request for feedback or critique.

Use the artist's own nouns, and never name a subject the text does not name. A
mention of their game does not make the text useless: take the subject out of
it and leave the game behind. Only when the text is entirely about their game,
their progress or themselves, and never says what is pictured, answer with
exactly NONE.

Examples:

"[WIP][OC][CC] Nissan HardBody Trophy Truck (Dr. Jekyll + Mr. Hyde advert)"
-> A Nissan HardBody trophy truck, as a Dr. Jekyll and Mr. Hyde advert.

"I was working on the test greenhouse scene for my noir adventure game "This
rain will never end" today. What do you think about it?"
-> A greenhouse scene from a noir adventure game.

"A harpoon is a throwable hunting weapon, used to get fish and larger sea
animals. It will certainly come in handy for the Vikings in our game!"
-> A harpoon, a throwable hunting weapon for Vikings.

"8 months of solo dev and the combat finally feels right. Wishlist us on Steam!"
-> NONE

Answer with one short sentence, or NONE. No preamble and no quotes.

The artist wrote:
{text}"""


# One post's text covers every asset in the pack it announced: 264k of the
# 618k rows pending here carry only 55k distinct texts, and the largest single
# text ("[LPC Expanded] Sit, Run, Jump, & More") is shared by 58k images. Asking
# the model once per row instead of once per text is the difference between
# 13 days and about one. Kept for the life of the process, so it also spans the
# chunks the scheduler hands us; a restart re-learns it, which costs nothing
# because the rows it already answered are no longer pending.
_focus_memo = {}


def _attempt(fn):
    """fn, but returning (value, None) or (None, exception).

    util.tmap re-raises in the consumer, which would abandon the rest of an
    in-flight batch. Every caller here already reports a failed row as
    (id, None, err) and leaves it pending, so the exception is data.
    """
    def go(arg):
        try:
            return fn(arg), None
        except Exception as e:                       # noqa: BLE001 - reported
            return None, e
    return go


def focus(db, limit=None, model=MODEL, where="true", redo=False, workers=PARALLEL,
          order="i.id"):
    """Distil the artist's words down to the part that is about the artwork.

    Writes `image_side.artist_text`, which source_text() then puts in the prompt
    slot attrs trusts above every captioner. "" means "asked, and the text said
    nothing about the image" - a real and common answer, and distinct from the
    NULL that means this row has not been looked at yet. Either way the row
    leaves the pending set, and `meta` is never touched.

    Rows are grouped by their text before anything is asked, so a pack post that
    covers 256 sprites in this chunk costs one call and one executemany.
    """
    from . import pg

    rows = db.execute(dupes.first(
        "SELECT i.id, s.meta FROM images i JOIN image_side s ON s.image_id = i.id",
        f"({where}) AND "
        + (pg.pending("artist-focus") if not redo
           else f"{pg.LIVE} AND i.has_meta"), limit, order=order)).fetchall()
    groups = {}
    for row in rows:
        groups.setdefault(raw_text(row["meta"]), []).append(row["id"])

    def distil(text):
        if len(text) < FOCUS_MIN:
            return unlabel(text)
        if text not in _focus_memo:
            out = ask(FOCUS_PROMPT.format(text=text[:FOCUS_MAX]), model, schema=None,
                      max_tokens=200).strip()
            _focus_memo[text] = "" if out.upper().startswith("NONE") else out
        return _focus_memo[text]

    texts = list(groups)
    for text, (out, err) in zip(texts, util.tmap(_attempt(distil), texts, workers)):
        ids = groups[text]
        if err is not None:
            for id_ in ids:
                yield id_, None, err
            continue
        db.executemany(
            "INSERT INTO image_side (image_id, artist_text) VALUES (?, ?)"
            " ON CONFLICT (image_id) DO UPDATE SET artist_text = EXCLUDED.artist_text",
            [(id_, out) for id_ in ids])
        # the stamp, and `aligned_at` off: artist_text is the one source align
        # trusts above every model and it arrives three stages after align
        # first looked (see align.UNSCORED).
        db.executemany("UPDATE images SET focus_at=?, aligned_at=NULL WHERE id=?",
                       [(utcnow(), id_) for id_ in ids])
        db.commit()
        for id_ in ids:
            yield id_, out, None


# Captioners to leave out of the merge, as a comma-separated `PAD_ATTRS_SKIP`.
# An ablation knob, not a setting: 96.6% of the `merged` captions written so far
# had no `qwen3-vl` source available while 846 of the 866 ruler subjects do, so
# the merge's measured value is not known to transfer to the rows the stage is
# actually running on. Dropping one source on the ruler is how that is asked
# (docs/measured/captioners.md § 14ah): 6 minutes of card against a 62-hour booking.
SKIP = [m for m in os.environ.get("PAD_ATTRS_SKIP", "").split(",") if m]


def build_prompt(db, row, blind=False, fields=None, template=None):
    """The prompt `run` sends for one image. Module level so a measurement can
    build the real thing without a model behind it - what fraction of these
    tokens is a fixed prefix decides whether prompt caching is worth anything
    (docs/measured/throughput.md § 14c)."""
    caps = db.execute(
        "SELECT model, text FROM captions c WHERE image_id=? AND model NOT IN"
        " ('merged'" + (", 'dataset'" if blind else "")
        + "".join(f", '{m}'" for m in SKIP) + ")"
        # a hand-written label is a caption row too (`gt-opus`, `gt-human`,
        # `gt-corpus`), and until 2026-10-09 the merge was handed it: 1,476
        # `merged` rows were written after their label, 957 of the 1,000
        # corpus-set rows among them, and they scored 0.741 on the subject
        # where a merge that had not read the answer scores 0.609 (§ 14hu)
        " AND c.model NOT LIKE 'gt-%'"
        # the neighbour keywords are the one source with no look at this
        # image behind them, and on a 28-image sample about half of them
        # were wrong ("pixel art cherries" for boxing gloves, "kirby" for a
        # pig). So they are admitted only once align has scored them against
        # the image and they cleared the gate - the same referee that
        # flagged the row in the first place, and a text forward already
        # paid for. Missing means align has not reached the row yet, and
        # omitting the source is the safe reading of that.
        " AND (c.model <> 'neighbours' OR EXISTS (SELECT 1 FROM align a"
        "  WHERE a.image_id = c.image_id AND a.source = 'neighbours'"
        f"  AND a.cos >= {GATE}))",
        (row["id"],)).fetchall()
    from .caption import CLEAR, layout
    meta = json.loads(row["meta"]) if isinstance(row["meta"], str) else (row["meta"] or {})
    lay = layout(meta.get("grid"))
    drawn = max(row["width"], row["height"]) // max(1, row["pixel_scale"])
    order = rank(drawn)
    # The trust order is this image's measured grounding where align has it,
    # and the static per-size ranking only where it has not. `rank` is a prior
    # over captioners; align.cos is this image's own answer, and picking the
    # top-scoring candidate rather than one at random names the right subject
    # 0.694 of the time against 0.498, +0.196 [+0.138,+0.254] paired over 173
    # images with a real choice - and +0.211 with `merged` excluded, so it is
    # not the ensemble's own answer leaking back in (docs/measured/captioners.md
    # § 14eh, probes/caption_rerank.py). align's "rank images, never sources"
    # is about its absolute scale across images; within one image, against the
    # one image vector, the comparison is the one it is calibrated for.
    cos = dict(db.execute("SELECT source, cos FROM align WHERE image_id = ?"
                          " AND cos IS NOT NULL", (row["id"],)))
    caps.sort(key=lambda c: (0, -cos[c[0]]) if c[0] in cos
              else (1, order.index(c[0]) if c[0] in order else len(order)))
    # only the captioners that actually spoke for this image are described,
    # numbered from 2: the artist's words are always item 1.
    sources = "\n".join(
        f"{i}. {m} - {DESCRIBERS.get(m, 'a vision model.')}"
        for i, (m, _) in enumerate(caps, 2))
    facts = (f"- {row['width']}x{row['height']} pixels"
             + (f" (drawn at {row['width'] // row['pixel_scale']}x"
                f"{row['height'] // row['pixel_scale']}, upscaled "
                f"{row['pixel_scale']}x)" if row["pixel_scale"] > 1 else "")
             + f"\n- {row['n_colors']} distinct colours"
             + f"\n- dominant colours: {', '.join((row['palette'] or [])[:6])}"
             # florence2 miscounts a montage's cells and every captioner
             # describes the grid instead of the subject (caption.LAYOUT)
             + (f"\n- {lay[1]} Describe what it depicts and"
                f" {'what changes across the frames' if lay[0] == 'gif' else 'how the cells differ'};"
                f" never state a frame, cell, row or column count."
                if lay else "")
             # florence2 cannot be told, and says "on a black background"
             + ("\n- the background is transparent; do not name a background colour"
                if (row["alpha_ratio"] or 0) > CLEAR else "")
             # a person looked at this one and said what it is, so `medium`
             # is not a question here. It goes in the measured-facts block
             # rather than the sources block because that is what it is: the
             # model is told never to contradict these, and the whole reason
             # the chip exists is that a 7016px concept sheet came back
             # "pixel art sprite sheet".
             + (f"\n- medium (established by a human, use this value"
                f" verbatim): {row['human_medium']}"
                if row["human_medium"] else ""))
    # align has scored the artist's words against the image on every row
    # that has any (67,907 of 67,907), so this costs a lookup, not a model.
    acos = db.execute("SELECT cos FROM align WHERE image_id=? AND source='artist'",
                      (row["id"],)).fetchone()
    trusted = blind or acos is None or acos[0] >= ARTIST_GATE
    # `template` is for a measurement of another ordering of the same pieces
    # (probes/attrs_arms.py's pre-§ 14dj prompt); the stage always sends PROMPT
    return (template or PROMPT).format(
        facts=facts, captions="\n".join(f"[{m}] {t}" for m, t in caps),
        sources=sources, source=source_text(None if blind else row),
        fields=fields or FIELDS_CAPTION,
        artist_rule=ARTIST_FIRST if trusted else ARTIST_LAST)


def run(db, limit=None, model=MODEL, where="true", redo=False, blind=False,
        workers=PARALLEL, order=None, unload_after=True):
    """Reconcile every source for an image into one caption.

    Writes the reconciled description back as the `merged` caption, which is
    the one embed.run_texts embeds - so a wrong Florence-2 caption stops being
    what the text search matches on.

    redo=True re-runs images already merged: use it after a heavier
    captioner (or a scrape that carried titles) has caught up with them.

    blind=True hides the artist's words and the source dataset's own caption.
    Only bench uses it: the labelled slice keeps its ground-truth caption in
    exactly the two places this function trusts most, so a scored ensemble
    would otherwise be scoring its ability to copy the answer.
    """
    from . import pg

    rows = db.execute(dupes.first(
        "SELECT i.id, i.width, i.height, i.n_colors, i.pixel_scale,"
        " i.alpha_ratio, i.human_medium, s.palette, s.meta, s.artist_text"
        " FROM images i LEFT JOIN image_side s ON s.image_id = i.id",
        f"({where}) AND "
        # pending is the stage's own stamp. It was "no merged caption" - not
        # "no style", which would have left every row immortal once the facet
        # half was paused, the one thing a stage here must never be.
        + (pg.pending("attrs") if not redo
           else f"{pg.LIVE} AND i.cap_wd_at IS NOT NULL")
        # the same clause pipeline.STAGES uses, from the same place: a member
        # of a variant family inherits its facets through `image_facets`
        # rather than paying 0.96s for the same answer. --redo still reaches
        # them, because re-running deliberately is not the same as pending.
        + ("" if redo else " AND " + variants.not_inherited()),
        limit, order=order or "i.id")).fetchall()
    # every prompt is built here, on this thread, because the connection
    # belongs to it; only the http call is handed to the pool.
    prompts = [build_prompt(db, row, blind, FIELDS_CAPTION) for row in rows]
    asker = _attempt(lambda p: ask(p, model, schema=CAPTION_SCHEMA))
    # try/finally, because the caller does not always reach the end: the
    # pipeline's _drain raises out of this loop after eight consecutive
    # failures, and leaving the merge model resident then means 9GB of card the
    # next stage waits on (pipeline.fits) rather than uses.
    try:
        for row, (a, err) in zip(rows, util.tmap(asker, prompts, workers)):
            if err is not None:
                yield row["id"], None, err
                continue
            now = utcnow()
            db.execute(pg.CAPTION, (row["id"], "merged", a["caption"], now))
            # the old text vector was built from the raw captions just replaced
            db.execute("DELETE FROM emb_text WHERE image_id=?", (row["id"],))
            db.execute("UPDATE images SET attrs_at=?, text_at=NULL,"
                       " aligned_at=NULL WHERE id=?", (now, row["id"]))
            db.commit()
            yield row["id"], a, None
    finally:
        # a standalone `pad attrs` hands the card back. False was the pipeline's,
        # while attrs was a stage sharing qwen3-vl with the captioner: evicting
        # it at every chunk end paid a ~9GB reload ~15x an hour (§ 14aa).
        if unload_after:
            unload()
