"""Ask qwen3-vl the facets.ASKED questions about an image, and score it against
the human answer key. Scratch: it decides whether a VLM can label at all."""
import base64, io, json, sys, time, urllib.request
from PIL import Image
from pad import db as dbmod, facets, util
from pad.caption import LLM_MAX_PX, PARALLEL
from pad.util import urlopen_retry

# caption.llamaswap() takes the host as a default argument rather than a
# module constant, so there is nothing to import.
LLM = "http://127.0.0.1:8090/v1"

MODEL = "qwen3-vl"

RULES = {
    "viewpoint": "Judge the projection the picture is drawn in, not what the "
                 "subject is. Drawn straight on with no depth at all is "
                 "'flat / no projection'. 'perspective' is for a photograph, a "
                 "3D render, or a scene with a vanishing point.",
    "outline": "An outline is a deliberate line of a different colour drawn "
               "around the subject's silhouette.",
    "dither": "Dithering is two colours alternating pixel by pixel to fake a "
              "third - a checkerboard or a scatter of single pixels in a "
              "gradient. Ordinary texture and noise are not dithering.",
    "edges": "'anti-aliased' means the artist put in-between tones along edges "
             "to soften them. Hard, blocky pixel steps are 'hard pixels'.",
}

PROMPT = ("You are looking at one image from a pixel art library.\n\n"
          + "\n\n".join(f"{a}: {q}\n{RULES[a]}\nAnswer with exactly one of: "
                        + " | ".join(v)
                        for a, (q, v) in facets.ASKED.items())
          + "\n\nAnswer 'unclear' whenever the picture genuinely does not "
            "settle the question - a contact sheet of many different drawings, "
            "or a subject too small to tell. Do not guess.\n"
            "Reply with JSON only.")

SCHEMA = {"type": "object", "additionalProperties": False,
          "required": list(facets.ASKED),
          "properties": {a: {"type": "string", "enum": list(v)}
                         for a, (_, v) in facets.ASKED.items()}}


def ask(path, model=MODEL, host=LLM):
    im = Image.open(path).convert("RGB")
    if max(im.size) > LLM_MAX_PX:
        im.thumbnail((LLM_MAX_PX, LLM_MAX_PX), Image.NEAREST)
    buf = io.BytesIO(); im.save(buf, format="PNG")
    body = json.dumps({
        "model": model, "max_tokens": 200, "temperature": 0,
        "chat_template_kwargs": {"enable_thinking": False},
        "reasoning_effort": "none",
        "response_format": {"type": "json_schema",
                            "json_schema": {"name": "askedfacets", "schema": SCHEMA}},
        "messages": [{"role": "user", "content": [
            {"type": "text", "text": PROMPT},
            {"type": "image_url", "image_url": {"url": "data:image/png;base64,"
             + base64.b64encode(buf.getvalue()).decode()}}]}],
    }).encode()
    req = urllib.request.Request(f"{host}/chat/completions", body,
                                 {"Content-Type": "application/json"})
    return json.loads(json.loads(urlopen_retry(req))["choices"][0]["message"]["content"])


if __name__ == "__main__":
    db = dbmod.connect()
    key = {}
    for r in db.execute("SELECT image_id, attr, value FROM attributes"
                        " WHERE attr NOT LIKE '%@%'"):
        key.setdefault(r["image_id"], {})[r["attr"]] = r["value"]
    rows = db.execute("SELECT id, clean_path FROM images WHERE id IN (%s)"
                      % ",".join(map(str, key))).fetchall()
    t = time.time()
    def go(r):
        try: return r["id"], ask(r["clean_path"])
        except Exception as e: return r["id"], {"error": repr(e)}
    out = dict(util.tmap(go, rows, workers=PARALLEL))
    dt = time.time() - t
    json.dump(out, open(sys.argv[1], "w"), indent=1)
    print(f"{len(out)} images in {dt:.1f}s = {len(out)/dt*60:.1f} img/min "
          f"({PARALLEL} in flight) -> 845,414 rows = {845414/(len(out)/dt)/3600:.1f}h")
    print("errors:", sum("error" in v for v in out.values()))

    # Strict and lenient, because `facets.ALIKE` names the pairs that are not a
    # disagreement - a fishbowl drawn straight on is flat *and* a side
    # elevation. `unclear` is alike to nothing, so the one behaviour the blind
    # trial found (a model that never declines) still shows up as error.
    print(f"\n{'attr':10s} {'n':>4s} {'majority':>9s} {'strict':>7s} {'lenient':>8s}"
          f"  {'model unclear':>13s} {'human unclear':>13s}")
    for attr in facets.ASKED:
        pairs = [(key[i][attr], out[i][attr]) for i in out
                 if attr in key.get(i, ()) and attr in out[i]]
        if not pairs:
            print(f"{attr:10s}    - no human answers (retired?)"); continue
        n = len(pairs)
        maj = max(sum(h == v for h, _ in pairs) for v in {h for h, _ in pairs}) / n
        strict = sum(h == m for h, m in pairs) / n
        lenient = sum(facets.agree(h, m) for h, m in pairs) / n
        print(f"{attr:10s} {n:4d} {maj:9.3f} {strict:7.3f} {lenient:8.3f}"
              f"  {sum(m == facets.UNCLEAR for _, m in pairs):13d}"
              f" {sum(h == facets.UNCLEAR for h, _ in pairs):13d}")
        conf = {}
        for h, m in pairs:
            if not facets.agree(h, m):
                conf[(h, m)] = conf.get((h, m), 0) + 1
        for (h, m), c in sorted(conf.items(), key=lambda kv: -kv[1])[:4]:
            print(f"           human {h!r} -> model {m!r}: {c}")
