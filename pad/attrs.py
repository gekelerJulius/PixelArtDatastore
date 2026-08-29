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

from .db import vec_table

PERSPECTIVES = ["side view", "top-down", "isometric", "front-facing", "three-quarter",
                "back view", "flat/no perspective", "unclear"]

SCHEMA = {
    "type": "object",
    "properties": {
        "caption": {"type": "string"},
        "style": {"type": "string"},
        "perspective": {"type": "string", "enum": PERSPECTIVES},
        "objects": {"type": "array", "items": {"type": "string"}},
    },
    "required": ["caption", "style", "perspective", "objects"],
}

# The sources are listed most-trustworthy first and the model is told to
# resolve disagreements in that order. It is not arbitrary: what the artist
# titled the piece is right about *what it is* far more often than a VLM is,
# and Florence-2 in particular hallucinates subjects for small sprites - it was
# the only captioner most of this corpus had, and it is the least reliable one.
PROMPT = """Several sources describe the same pixel art image and they
disagree. Resolve every disagreement by trusting them in this order:

1. What the artist said (title/description). It names what the image actually
   depicts. If it names a subject and a model names a different one, THE
   ARTIST IS RIGHT AND THE MODEL IS WRONG: describe the artist's subject, in
   the artist's words, and drop the model's. It is often terse or jokey and
   sometimes says nothing about the image at all - only then ignore it.
{sources}

Describe only what the sources support: never invent a detail of your own, and
never state what the image does *not* contain.

Commit to a subject. The sources will disagree about what the image depicts -
that is why they are ranked. Take the subject named by the artist; if the
artist said nothing, take the subject named by the highest-ranked source that
names one, and write it as a plain statement. Do NOT retreat to "two shapes",
"an abstract arrangement" or "several objects" merely because the sources
disagree: a named subject that turns out wrong is more useful than a
description of coloured rectangles, which is true of every image here. Only if
no source names any subject at all should you describe shapes and colours.

Measured facts (authoritative, never contradict these):
{facts}

What the artist said:
{source}

Model descriptions, most trustworthy first:
{captions}

Write the caption as a plain description of the image: never mention the
sources, the artist or this instruction, and never quote a hex colour code.
Every entry in `objects` must be something your own caption describes.

Return JSON: `caption` (two or three sentences describing the image, the
reconciled description), `style` (a short phrase, e.g. "8-bit RPG sprite",
"1-bit monochrome", "isometric game tile"), `perspective` (one of the allowed
values), and `objects` (lowercase singular nouns for what is depicted, most
important first, at most six - things in the picture, never the medium itself:
not "pixel art", "sprite" or "background")."""

# What each captioner is, and how far to trust it. The order is measured, not
# assumed - `pad bench caption` scores every one of these against sprites whose
# subject is known, and on this corpus the 0.77B specialist beats the quantised
# 8B generalist at naming what a sprite is. Every model here still invents a
# subject for a small enough sprite; the artist's words above them are the only
# source that does not.
DESCRIBERS = {
    "dataset": "the caption the source dataset shipped with the image.",
    "florence2": ("a small, fast captioner. It is the most accurate of these at"
                  " naming a sprite's subject, but it describes a sheet of"
                  " several sprites as if it were one of them."),
    "joycaption": ("a captioner trained on digital art and illustration. Good on"
                   " style, materials and composition; as likely as any to name"
                   " the wrong subject outright."),
    "qwen3-vl:8b": ("a general vision-language model. Fluent and detailed, and"
                    " the least reliable here about what the image depicts: it"
                    " reads abstract shapes as characters."),
    "wd-tagger": ("an illustration tagger, not a describer: a list of tags with"
                  " nothing joining them. It only names what it recognises, so"
                  " what it does say is worth more than how little it says."),
}
# The order flips with size, and that is measured, not assumed: on 16-32px game
# sprites florence2 names the subject right more often than joycaption (0.435 vs
# 0.442 family, 0.221 vs 0.175 exact), and on the 128x128 LPC characters
# joycaption wins (0.313 vs 0.287). A small model reads a small sprite; a big
# one has something to look at once there is detail to see.
SMALL_FIRST = ["dataset", "florence2", "wd-tagger", "joycaption", "qwen3-vl:8b"]
BIG_FIRST = ["dataset", "joycaption", "florence2", "qwen3-vl:8b", "wd-tagger"]

# what a source dataset calls the artist's own words, across the sources here
SOURCE_FIELDS = ("title", "description", "selftext", "alt", "caption",
                 "caption_normalized", "tags", "flair")
def rank(drawn_px):
    """The captioners in descending trust for a sprite this many pixels across."""
    return SMALL_FIRST if drawn_px < 32 else BIG_FIRST


def source_text(meta):
    """The artist's own words, if the source dataset kept any."""
    d = json.loads(meta or "{}")
    out = [f"{k}: {v}" for k in SOURCE_FIELDS
           if (v := str(d.get(k) or "").strip()) and v not in ("[]", "None")]
    return "\n".join(out) or "(nothing - this source carried no title or description)"


# llama-swap in front of llama.cpp, OpenAI-compatible. "qwen-heavy"
# (Qwen3.8-27B) is also served there and is deliberately not the default.
LLM = os.environ.get("PAD_LLM", "http://127.0.0.1:8090/v1")
MODEL = os.environ.get("PAD_LLM_MODEL", "qwen-daily")


def unload(host=LLM):
    """Ask llama-swap to evict the merge model.

    It holds ~9GB until its own idle timeout, and the stage after this one
    wants the card. The pipeline survives that by waiting (pipeline.gpu_busy),
    which is five minutes of nothing per attrs chunk.
    """
    with contextlib.suppress(Exception):
        urllib.request.urlopen(host.removesuffix("/v1") + "/unload", timeout=30).read()


def ask(prompt, model=MODEL, host=LLM):
    body = json.dumps({
        "model": model, "messages": [{"role": "user", "content": prompt}],
        "temperature": 0, "max_tokens": 600,
        # Qwen3.6 reasons by default and spends the whole token budget doing it
        # before it writes a character of the answer - 39s and an empty result.
        "chat_template_kwargs": {"enable_thinking": False},
        "response_format": {"type": "json_schema",
                            "json_schema": {"name": "facets", "schema": SCHEMA}},
    }).encode()
    req = urllib.request.Request(f"{host}/chat/completions", body,
                                 {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=300) as r:
        return json.loads(json.loads(r.read())["choices"][0]["message"]["content"])


def run(db, limit=None, model=MODEL, where="1", redo=False, blind=False):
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
    vec_table(db, "emb_text", 1024)   # may not exist yet; the delete needs it
    rows = db.execute(
        f"SELECT id, width, height, n_colors, palette, pixel_scale, meta FROM images "
        f"WHERE ({where})" + ("" if redo else " AND style IS NULL")
        + " AND id IN (SELECT image_id FROM captions WHERE model != 'merged')"
        + (f" LIMIT {int(limit)}" if limit else "")
    ).fetchall()
    for row in rows:
        caps = db.execute(
            "SELECT model, text FROM captions WHERE image_id=? AND model NOT IN"
            " ('merged'" + (", 'dataset'" if blind else "") + ")",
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
        text = "\n".join(f"[{m}] {t}" for m, t in caps)
        try:
            a = ask(PROMPT.format(facts=facts, captions=text, sources=sources,
                                  source=source_text(None if blind else row["meta"])),
                    model)
        except Exception as e:
            yield row["id"], None, e
            continue
        db.execute("UPDATE images SET style=?, perspective=?, objects=? WHERE id=?",
                   (a["style"], a["perspective"], json.dumps(a["objects"][:6]), row["id"]))
        db.execute("INSERT OR REPLACE INTO captions VALUES (?,'merged',?,?)",
                   (row["id"], a["caption"], time.time()))
        # the old text vector was built from the raw captions this just replaced
        db.execute("DELETE FROM emb_text WHERE image_id=?", (row["id"],))
        db.commit()
        yield row["id"], a, None
    unload()
