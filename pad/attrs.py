"""Merge the caption ensemble into structured facets.

Rather than forcing four different VLMs to emit matching JSON, every captioner
writes free text and one text model reconciles them here, with the
deterministic features (size, colour count, palette) supplied as ground truth
it is not allowed to contradict.
"""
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
2. qwen3-vl - a strong vision model.
3. florence2 - {florence}

Describe only what the sources support: never invent a detail of your own, and
never state what the image does *not* contain. Name the subject the artist
named; if no source names one, describe the shapes and colours instead.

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

# Florence-2 is not uniformly bad, it is bad below ~32 drawn pixels: measured
# against the pixelgpt prompts (24x24) it names the wrong subject roughly two
# times in three, while on 64px-and-up sprites its subject is usually right.
# Its other failure is a sheet: it describes one frame as the whole image.
FLORENCE_SMALL = ("a small, fast vision model. At this sprite size it invents"
                  " subjects: take its style, colours and composition, and"
                  " ignore what it says the image depicts unless a source above"
                  " agrees.")
FLORENCE_BIG = ("a small, fast vision model, reasonably reliable at this size."
                " Take from it only what nothing above contradicts. If the"
                " image is a sheet of several sprites it will describe one of"
                " them as if it were the whole image.")

# what a source dataset calls the artist's own words, across the sources here
SOURCE_FIELDS = ("title", "description", "selftext", "alt", "caption",
                 "caption_normalized", "tags", "flair")
# most trusted last-word first; anything unlisted sorts after these
TRUST = ["dataset", "qwen3-vl:8b", "internvl3.5-8b", "joycaption", "florence2"]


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


def run(db, limit=None, model=MODEL, where="1", redo=False):
    """Reconcile every source for an image into one caption plus facets.

    Writes the reconciled description back as the `merged` caption, which is
    the one embed.run_texts embeds - so a wrong Florence-2 caption stops being
    what the text search matches on.

    redo=True re-runs images that already have facets: use it after a heavier
    captioner (or a scrape that carried titles) has caught up with them.
    """
    vec_table(db, "emb_text", 1024)   # may not exist yet; the delete needs it
    rows = db.execute(
        f"SELECT id, width, height, n_colors, palette, pixel_scale, meta FROM images "
        f"WHERE ({where})" + ("" if redo else " AND style IS NULL")
        + " AND id IN (SELECT image_id FROM captions WHERE model != 'merged')"
        + (f" LIMIT {int(limit)}" if limit else "")
    ).fetchall()
    for row in rows:
        caps = db.execute("SELECT model, text FROM captions WHERE image_id=?"
                          " AND model != 'merged'", (row["id"],)).fetchall()
        caps.sort(key=lambda c: TRUST.index(c[0]) if c[0] in TRUST else len(TRUST))
        facts = (f"- {row['width']}x{row['height']} pixels"
                 + (f" (drawn at {row['width'] // row['pixel_scale']}x"
                    f"{row['height'] // row['pixel_scale']}, upscaled "
                    f"{row['pixel_scale']}x)" if row["pixel_scale"] > 1 else "")
                 + f"\n- {row['n_colors']} distinct colours"
                 + f"\n- dominant colours: {', '.join(json.loads(row['palette'])[:6])}")
        text = "\n".join(f"[{m}] {t}" for m, t in caps)
        try:
            drawn = max(row["width"], row["height"]) // max(1, row["pixel_scale"])
            a = ask(PROMPT.format(facts=facts, captions=text,
                                  source=source_text(row["meta"]),
                                  florence=FLORENCE_SMALL if drawn < 32
                                  else FLORENCE_BIG), model)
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
