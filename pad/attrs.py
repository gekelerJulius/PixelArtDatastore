"""Merge the caption ensemble into structured facets.

Rather than forcing four different VLMs to emit matching JSON, every captioner
writes free text and one text model reconciles them here, with the
deterministic features (size, colour count, palette) supplied as ground truth
it is not allowed to contradict.
"""
import contextlib
import json
import os
import time
import urllib.request

from . import util
from .align import GATE
from .db import vec_table

PERSPECTIVES = ["side view", "top-down", "isometric", "front-facing", "three-quarter",
                "back view", "flat/no perspective", "unclear"]
# The coarse class the curriculum in docs/generation.md turns on. `style` stays
# free text next to it: "8-bit RPG sprite" is the useful description and this is
# the handle you can GROUP BY. Its whole point is being allowed to say the image
# is not pixel art - a 7016px hand-drawn concept sheet was tagged "pixel art
# sprite sheet", and that is a poisoned conditioning value, not a bad caption.
MEDIA = ["pixel art", "digital painting", "vector or flat illustration",
         "line art or sketch", "3d render", "photograph", "unclear"]
# Every list below ends in an escape hatch on purpose. Constrained decoding
# makes the model return one of these values whatever it thinks, so without a
# way to say "none" it must pick a real one: a sword sprite on a black
# background has no time of day and no terrain, and forcing a choice there is
# the same invention the ensemble is already being fixed for.
TIMES = ["day", "night", "dawn or dusk", "indoor or artificial light",
         "unclear", "not applicable"]
SETTINGS = ["forest", "grassland", "desert", "snow or ice", "mountains",
            "cave or dungeon", "beach or coast", "underwater", "swamp",
            "volcanic", "city or town", "building interior", "sky or space",
            "no setting - isolated subject", "unclear"]

SCHEMA = {
    "type": "object",
    "properties": {
        "caption": {"type": "string"},
        "style": {"type": "string"},
        "medium": {"type": "string", "enum": MEDIA},
        "perspective": {"type": "string", "enum": PERSPECTIVES},
        "time_of_day": {"type": "string", "enum": TIMES},
        "setting": {"type": "string", "enum": SETTINGS},
        "mood": {"type": "string"},
        "objects": {"type": "array", "items": {"type": "string"}},
        "characters": {"type": "array", "items": {"type": "string"}},
        "items": {"type": "array", "items": {"type": "string"}},
        "scenery": {"type": "array", "items": {"type": "string"}},
    },
    "required": ["caption", "style", "medium", "perspective", "time_of_day",
                 "setting", "mood", "objects", "characters", "items", "scenery"],
}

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
# hand-labelled subjects (docs/measured.md § 2f): the artist names the subject
# 0.379 [0.276, 0.483] at or above 0.10 and 0.132 [0.057, 0.226] below, a
# difference of +0.247 [+0.107, +0.377]. Deliberately not align.GATE (0.068),
# which does not separate this question at all - 0.132 against 0.133 across it.
# The artist is demoted, never dropped: a 64-token text tower cannot tell a
# terse-but-correct title from a misleading one, and *Candle in the Clouds* is
# the failure in both directions.
# 0.148 is `emb_pixel`'s text tower, which is what `align` writes since the
# migration; on base SigLIP2 the same balanced-accuracy sweep put the optimum
# at 0.0968 and the gate separated much worse (balanced accuracy 0.578 against
# 0.659, docs/measured.md § 4c). Each is confirmed twice - by the sweep and by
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

PROMPT = """Several sources describe the same pixel art image and they
disagree. Resolve every disagreement by trusting them in this order:

{artist_rule}
{sources}

Describe only what the sources support: never invent a detail of your own, and
never state what the image does *not* contain.

{subject_rule}

Measured facts (authoritative, never contradict these):
{facts}

What the artist said:
{source}

Model descriptions, most trustworthy first:
{captions}

Write the caption as a plain description of the image: never mention the
sources, the artist or this instruction, and never quote a hex colour code.
Every entry in `objects` must be something your own caption describes.

Not everything here is pixel art. The corpus holds digital paintings, vector
illustration, sketches and screenshots too, and they are wanted as themselves.
Say what the image actually is: `medium` and `style` must describe the real
one, never "pixel art" by default.

Several fields exist only for images that have them. A single sprite on a
plain background has no time of day and no terrain - answer "not applicable"
or "no setting - isolated subject" there, and leave `characters`, `items` or
`scenery` as an empty list. An empty answer is correct and useful; a guessed
one is neither.

Return JSON:
- `caption` - two or three sentences describing the image, the reconciled
  description.
- `style` - a short phrase, e.g. "8-bit RPG sprite", "1-bit monochrome",
  "isometric game tile".
- `medium`, `perspective`, `time_of_day`, `setting` - one of the allowed values.
- `mood` - two or three words for the vibe, e.g. "bright and playful",
  "grim dark fantasy". "" if the image does not carry one.
- `objects` - lowercase singular nouns for what is depicted, most important
  first, at most six. Things in the picture, never the medium itself: not
  "pixel art", "sprite" or "background".
- `characters`, `items`, `scenery` - the same things again, split by what they
  are: living beings (people, animals, monsters); portable objects, equipment
  and props; and terrain, architecture and background features. A thing may
  appear in only one. Do not guess whether a character is friend or foe -
  nothing in the picture says so."""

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


# The paragraph above's subject rule, in two versions, chosen per image by
# whether anything corroborates the top-ranked source (entry 8).
#
# Measured 2026-09-03 on the 806 scorable hand-labelled subjects, using only
# the captions the whole corpus has - florence2, wd-tagger, and `dataset` where
# the source supplied one: when the top-ranked caption shares a content word
# with another, it names the subject 0.513 of the time (n=269); when nothing
# corroborates it, 0.244 (n=537). The split survives the two confounds that
# have wrecked four experiments here - it holds inside ten of the twelve
# sources with both cells populated, and it is flat in drawn size (0.24 / 0.25
# / 0.25 uncorroborated below 32px, 32-63px and at 64px and above), so it is
# not "small sprites are hard" wearing a hat. docs/measured.md § 12.
#
# Corpus-wide that is 381,068 images (54.9%) with nothing corroborating them.
# Committing there states a subject that is wrong three times in four as fact;
# abstaining costs the quarter that were right and keeps every other facet,
# which is the trade docs/generation.md asks for - a confident wrong value in
# the conditioning prefix is worse than a missing one.
COMMIT = """Commit to a subject. The sources will disagree about what the image
depicts - that is why they are ranked. Take the subject named by the
highest-ranked source above that names one, and write it as a plain statement.
Do NOT retreat to "two shapes", "an abstract arrangement" or "several objects"
merely because the sources disagree: a named subject that turns out wrong is
more useful than a description of coloured rectangles, which is true of every
image here. Only if no source names any subject at all should you describe
shapes and colours."""

ABSTAIN = """No two sources here name the same thing, so there is no agreed
subject to take. Describe what the image demonstrably is - its shapes, colours,
arrangement and any text it contains - and do NOT pick one source's guess and
state it as fact. Every other field is still wanted: the size, the palette, the
medium and the perspective are as reliable here as anywhere. An honest
"unclear" beats an invented subject."""

# How many other sources must share a content word with the top-ranked one
# before its subject is stated as fact. 1, on the two captioners every row has;
# the eval set's four-to-five opinions want 2 (0.442 against 0.327 at 1), so
# this moves when entry 0's second opinions reach the whole corpus.
CORROBORATED = 1


# Trust order for the merge, re-measured 2026-09-02 on the 809 hand-labelled
# subjects (docs/measured.md § 2d), subj@12 with a bootstrap over images:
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
    upstream bug (docs/measured.md § 7) and this is not the fix for it, but the
    de-duplication is right on its own terms and it is what took `focus` from
    crashing on two rows in three to running.
    """
    d = json.loads(meta or "{}")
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
MODEL = os.environ.get("PAD_LLM_MODEL", "qwen-daily")
# In-flight requests to llama.cpp. ONE, measured, and not for want of trying:
#   - the server serialises anyway unless it is started with `-np`, and
#     llama-swap answers 429 in 5ms rather than queueing the surplus;
#   - with `-np 8` it does run them together, and gains 32 -> 38 calls/min. The
#     experts live in system RAM (--n-cpu-moe 36), so eight concurrent requests
#     are eight times the work for the same 8 P-cores; batching amortises a
#     memory read, and this is compute-bound;
#   - and that build then dies. `-np 8`, and `-c 8192` at any -np, both abort
#     with "CUDA error: an illegal memory access" two requests in. An unattended
#     multi-day run is worth more than 18%.
# Raise it only against a server that has the slots and has been left running.
PARALLEL = int(os.environ.get("PAD_LLM_PARALLEL", 1))


def unload(host=LLM):
    """Ask llama-swap to evict the merge model.

    It holds ~9GB until its own idle timeout, and the stage after this one
    wants the card. The pipeline survives that by waiting (pipeline.gpu_busy),
    which is five minutes of nothing per attrs chunk.
    """
    with contextlib.suppress(Exception):
        urllib.request.urlopen(host.removesuffix("/v1") + "/unload", timeout=30).read()


def ask(prompt, model=MODEL, host=LLM, schema=SCHEMA, max_tokens=600):
    body = json.dumps({
        "model": model, "messages": [{"role": "user", "content": prompt}],
        "temperature": 0, "max_tokens": max_tokens,
        # Qwen3.6 reasons by default and spends the whole token budget doing it
        # before it writes a character of the answer - 39s and an empty result.
        "chat_template_kwargs": {"enable_thinking": False},
        # the same switch again, spelled ollama's way: it ignores
        # chat_template_kwargs (and its own `think: false`, over the OpenAI
        # route), so qwen3:4b reasons for the whole 600 tokens and returns
        # content="" with the answer in a `reasoning` field. llama.cpp ignores
        # the unknown key, so one body serves both endpoints.
        "reasoning_effort": "none",
        **({"response_format": {"type": "json_schema",
                                "json_schema": {"name": "facets", "schema": schema}}}
           if schema else {}),
    }).encode()
    req = urllib.request.Request(f"{host}/chat/completions", body,
                                 {"Content-Type": "application/json"})
    out = json.loads(util.urlopen_retry(req))["choices"][0]["message"]["content"]
    return json.loads(out) if schema else out




# Below this, the text is a title and already is what it says. Distilling
# "Goblin warrior sprite" costs a call to be told "Goblin warrior sprite", and
# risks the paraphrase drifting off the artist's own nouns, which are the whole
# reason this slot outranks four vision models.
FOCUS_MIN = 120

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


def focus(db, limit=None, model=MODEL, where="1", redo=False, workers=PARALLEL):
    """Distil the artist's words down to the part that is about the artwork.

    Writes `images.artist_text`, which source_text() then puts in the prompt
    slot attrs trusts above every captioner. "" means "asked, and the text said
    nothing about the image" - a real and common answer, and distinct from the
    NULL that means this row has not been looked at yet. Either way the row
    leaves the pending set, and `meta` is never touched.

    Rows are grouped by their text before anything is asked, so a pack post that
    covers 256 sprites in this chunk costs one call and one executemany.
    """
    rows = db.execute(
        f"SELECT id, meta FROM images i WHERE ({where}) AND meta IS NOT NULL"
        + ("" if redo else " AND artist_text IS NULL")
        + (f" LIMIT {int(limit)}" if limit else "")
    ).fetchall()
    groups = {}
    for row in rows:
        groups.setdefault(raw_text(row["meta"]), []).append(row["id"])

    def distil(text):
        if len(text) < FOCUS_MIN:
            return unlabel(text)
        if text not in _focus_memo:
            out = ask(FOCUS_PROMPT.format(text=text), model, schema=None,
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
        db.executemany("UPDATE images SET artist_text=? WHERE id=?",
                       [(out, id_) for id_ in ids])
        db.commit()
        for id_ in ids:
            yield id_, out, None


def run(db, limit=None, model=MODEL, where="1", redo=False, blind=False,
        workers=PARALLEL, order=None):
    """Reconcile every source for an image into one caption plus facets.

    Writes the reconciled description back as the `merged` caption, which is
    the one embed.run_texts embeds - so a wrong Florence-2 caption stops being
    what the text search matches on.

    redo=True re-runs images that already have facets: use it after a heavier
    captioner (or a scrape that carried titles) has caught up with them.

    blind=True hides the artist's words and the source dataset's own caption.
    Only bench uses it: the labelled slice keeps its ground-truth caption in
    exactly the two places this function trusts most, so a scored ensemble
    would otherwise be scoring its ability to copy the answer.
    """
    from .bench import agreement   # numpy, and bench pulls embed in with it
    vec_table(db, "emb_text", 1024)   # may not exist yet; the delete needs it
    rows = db.execute(
        f"SELECT id, width, height, n_colors, palette, pixel_scale, meta, artist_text"
        f" FROM images "
        f"WHERE ({where})" + ("" if redo else " AND style IS NULL")
        + " AND id IN (SELECT image_id FROM captions WHERE model != 'merged')"
        + (f" ORDER BY {order}" if order else "")
        + (f" LIMIT {int(limit)}" if limit else "")
    ).fetchall()
    def prompt_for(row):
        caps = db.execute(
            "SELECT model, text FROM captions c WHERE image_id=? AND model NOT IN"
            " ('merged'" + (", 'dataset'" if blind else "") + ")"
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
        drawn = max(row["width"], row["height"]) // max(1, row["pixel_scale"])
        order = rank(drawn)
        caps.sort(key=lambda c: order.index(c[0]) if c[0] in order else len(order))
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
                 + f"\n- dominant colours: {', '.join(json.loads(row['palette'])[:6])}")
        # align has scored the artist's words against the image on every row
        # that has any (67,907 of 67,907), so this costs a lookup, not a model.
        acos = db.execute("SELECT cos FROM align WHERE image_id=? AND source='artist'",
                          (row["id"],)).fetchone()
        trusted = blind or acos is None or acos[0] >= ARTIST_GATE
        # free: the captions are already fetched and already in trust order.
        corroboration = agreement(caps[0][1], [t for _, t in caps[1:]]) if caps else 0
        return PROMPT.format(
            facts=facts, captions="\n".join(f"[{m}] {t}" for m, t in caps),
            sources=sources, source=source_text(None if blind else row),
            artist_rule=ARTIST_FIRST if trusted else ARTIST_LAST,
            subject_rule=COMMIT if corroboration >= CORROBORATED else ABSTAIN)

    # every prompt is built here, on this thread, because the sqlite connection
    # belongs to it; only the http call is handed to the pool.
    prompts = [prompt_for(row) for row in rows]
    asker = _attempt(lambda p: ask(p, model))
    # try/finally, because the caller does not always reach the end: the
    # pipeline's _drain raises out of this loop after eight consecutive
    # failures, and leaving the merge model resident then means 9GB of card the
    # next stage waits on (gpu_busy) rather than uses.
    try:
        for row, (a, err) in zip(rows, util.tmap(asker, prompts, workers)):
            if err is not None:
                yield row["id"], None, err
                continue
            db.execute(
                "UPDATE images SET style=?, medium=?, perspective=?, time_of_day=?,"
                " setting=?, mood=?, objects=?, characters=?, items=?, scenery=?"
                " WHERE id=?",
                (a["style"], a["medium"], a["perspective"], a["time_of_day"],
                 a["setting"], a["mood"], json.dumps(a["objects"][:6]),
                 json.dumps(a["characters"][:6]), json.dumps(a["items"][:6]),
                 json.dumps(a["scenery"][:6]), row["id"]))
            db.execute("INSERT OR REPLACE INTO captions VALUES (?,'merged',?,?)",
                       (row["id"], a["caption"], time.time()))
            # the old text vector was built from the raw captions just replaced
            db.execute("DELETE FROM emb_text WHERE image_id=?", (row["id"],))
            db.commit()
            yield row["id"], a, None
    finally:
        unload()
