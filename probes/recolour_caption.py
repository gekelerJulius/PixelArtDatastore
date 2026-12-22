"""Entry 17: can a recolour borrow its family rep's merged caption, with only
the colour words rewritten?

A proved recolour (`variants.relation`) carries every pixel of the rep to one
colour of the member, so the colour change is exact, not estimated: per rep
colour, the member colour at the same pixels and its share of the opaque
drawing. Both are named off the XKCD survey (the words people use, nearest in
Lab), and qwen3-vl, text only, rewrites the rep's caption with that list.

Sample: live non-rep members of a `variant` family whose rep *and* themselves
hold a `merged` caption (521 on 2026-10-04) - the member's own merge is the
reference arm. Three arms per member: the rep's caption as it is, rewritten,
and the member's own.

Two scorers, because each is blind somewhere:
  pick   SigLIP2: cos(caption, member) > cos(caption, rep), on the stored
         `emb_image` vectors - does the caption say *which* of the two it is.
         The text tower truncates at 64 tokens, so a colour named late is
         invisible to it.
  f1     colour-word F1 against the member's own merge - no truncation, but
         the reference is one captioner's wording.
Paired bootstrap over families (members of one family share a rep).

    .venv/bin/python probes/recolour_caption.py prep     # CPU: sample + colour maps
    .venv/bin/python probes/recolour_caption.py rewrite  # qwen3-vl, needs the card
    .venv/bin/python probes/recolour_caption.py score    # SigLIP2 text tower

§ 14ha adds the content half, which the pick-rate cannot score:
    .venv/bin/python probes/recolour_caption.py colourfree      # qwen3-vl, the card
    .venv/bin/python probes/recolour_caption.py content [strict]

§ 14hb: can per-member text that already exists close A's lead?
    .venv/bin/python probes/recolour_caption.py sources         # CPU
    .venv/bin/python probes/recolour_caption.py remerge         # qwen3-vl, the card
    .venv/bin/python probes/recolour_caption.py close [strict]

§ 14hc / § 14hd: the stripper's text against an LLM target, then a parse
(`phrase` reads `variants.uncoloured` as it is now; `improve` pins § 14hc's
cut to b62acf2):
    .venv/bin/python -m probes.recolour_caption target           # qwen3-vl, the card
    .venv/bin/python -m probes.recolour_caption phrase|improve   # CPU
"""
import json
import re
import sys
from pathlib import Path

import numpy as np

from pad import attrs, db as padb, util, variants

OUT = Path(__file__).with_suffix(".json")
SEED = 0

PROMPT = """Below is a caption written for a pixel-art image. A second image is \
the same drawing with its colours changed as listed (old colour -> new colour, \
share of the drawing's pixels). Rewrite the caption so it describes the second \
image: change only the colour words that the list contradicts, and keep every \
other word as it is. If no colour word is affected, return the caption \
unchanged. Return only the caption.

Colour changes:
{changes}

Caption:
{caption}"""


BASIC = ("red", "dark red", "maroon", "orange", "yellow", "gold", "green",
         "dark green", "light green", "olive", "teal", "cyan", "blue", "dark blue",
         "light blue", "navy blue", "purple", "violet", "lavender", "pink",
         "magenta", "brown", "dark brown", "tan", "beige", "cream", "peach",
         "black", "white", "grey", "dark grey", "light grey")


def _names():
    import cv2
    from matplotlib.colors import XKCD_COLORS, to_rgb
    # The full survey names a slate-grey -> french-blue shift "lichen" and
    # "dusk", which no caption says, and turns every shade nudge into a change.
    # These are the survey's points for the words captioners write.
    names = [n for n in BASIC if "xkcd:" + n in XKCD_COLORS]
    rgb = np.array([to_rgb(XKCD_COLORS["xkcd:" + n]) for n in names], np.float32)
    lab = cv2.cvtColor(rgb[None], cv2.COLOR_RGB2Lab)[0]
    return names, lab


def name_of(rgb, _cache={}):
    """XKCD names for uint8 RGB rows, nearest in Lab (opencv's float Lab)."""
    import cv2
    if not _cache:
        _cache["n"], _cache["lab"] = _names()
    lab = cv2.cvtColor((rgb.astype(np.float32) / 255)[None], cv2.COLOR_RGB2Lab)[0]
    d = ((lab[:, None] - _cache["lab"][None]) ** 2).sum(-1)
    return [_cache["n"][i] for i in d.argmin(1)]


def changes(rep_path, mem_path, top=8, floor=0.02):
    """[(old name, new name, share)] for the colour words a recolour changes,
    or None when the pair no longer proves as a recolour."""
    A, B = variants._rgba(rep_path), variants._rgba(mem_path)
    if A is None or B is None:
        return None
    if A.shape != B.shape:
        A, B = variants._unscale(A, B)
        if A is None:
            return None
    # alpha is not a colour: only pixels the rep actually draws count
    m = A[..., 3].ravel() > 0
    fa = A.reshape(-1, 4)[m][:, :3]
    fb = B.reshape(-1, 4)[m][:, :3]
    if not len(fa):
        return None
    pairs, n = np.unique(np.hstack([fa, fb]), axis=0, return_counts=True)
    na, nb = name_of(pairs[:, :3]), name_of(pairs[:, 3:])
    share = {}
    for a, b, k in zip(na, nb, n):
        if a != b:
            share[(a, b)] = share.get((a, b), 0) + k / len(fa)
    got = sorted(((a, b, s) for (a, b), s in share.items() if s >= floor),
                 key=lambda x: -x[2])
    return got[:top]


def prep():
    d = padb.connect()
    rows = d.execute(
        "SELECT m.image_id, g.rep, g.id,"
        "       coalesce(i.clean_path, i.path), coalesce(r.clean_path, r.path),"
        "       cm.text, cr.text"
        "  FROM membership m JOIN groups g ON g.id = m.group_id"
        "  JOIN images i ON i.id = m.image_id JOIN images r ON r.id = g.rep"
        "  JOIN captions cm ON cm.image_id = m.image_id AND cm.model = 'merged'"
        "  JOIN captions cr ON cr.image_id = g.rep AND cr.model = 'merged'"
        " WHERE g.kind = 'variant' AND i.state = 'live' AND m.image_id <> g.rep"
        " ORDER BY m.image_id").fetchall()
    print(f"{len(rows)} members with both merges", flush=True)
    out = []
    for k, (mid, rid, fam, mp, rp, mtext, rtext) in enumerate(rows):
        ch = changes(rp, mp)
        if ch is not None:
            out.append(dict(id=mid, rep=rid, family=fam, member_caption=mtext,
                            rep_caption=rtext, changes=ch))
        if (k + 1) % 100 == 0:
            print(f"  {k + 1}/{len(rows)}", flush=True)
    print(f"{len(out)} proved and mapped, {sum(not r['changes'] for r in out)}"
          " with no colour-name change", flush=True)
    json.dump(out, open(OUT, "w"), indent=1)


def rewrite():
    rows = json.load(open(OUT))

    def one(r):
        if not r["changes"]:
            return r["rep_caption"]
        lines = "\n".join(f"- {a} -> {b} ({s:.0%})" for a, b, s in r["changes"])
        return attrs.ask(PROMPT.format(changes=lines, caption=r["rep_caption"]),
                         schema=None, max_tokens=400).strip()

    import time
    t = time.time()
    for k, (r, text) in enumerate(zip(rows, util.tmap(one, rows, workers=attrs.PARALLEL))):
        r["rewritten"] = text
        if (k + 1) % 50 == 0:
            print(f"  {k + 1}/{len(rows)} ({(k + 1) / (time.time() - t) * 60:.0f}/min)",
                  flush=True)
    print(f"{len(rows)} rewritten in {time.time() - t:.0f}s", flush=True)
    json.dump(rows, open(OUT, "w"), indent=1)


COLOUR_WORDS = None


def colour_words(text):
    global COLOUR_WORDS
    if COLOUR_WORDS is None:
        # the basic terms and every single-word XKCD name
        COLOUR_WORDS = {w for n in _names()[0] for w in n.split()} | {
            "grey", "gray", "golden", "silver"}
        COLOUR_WORDS -= {"dark", "light", "pale", "bright", "deep", "dull", "pastel",
                         "medium", "very", "dirty", "faded", "dusty", "pure", "true",
                         "electric", "neon", "hot", "soft", "muted", "warm", "cool",
                         "ugly", "baby", "off", "military", "royal", "sea", "sky",
                         "night", "ice", "sand", "stone", "earth", "camo", "light"}
    return {w for w in re.findall(r"[a-z]+", text.lower()) if w in COLOUR_WORDS}


def f1(a, ref):
    if not a and not ref:
        return 1.0
    tp = len(a & ref)
    return 2 * tp / (len(a) + len(ref)) if (a or ref) else 0.0


def score():
    from pad import embed
    rows = [r for r in json.load(open(OUT)) if "rewritten" in r]
    d = padb.connect()
    ids = sorted({r["id"] for r in rows} | {r["rep"] for r in rows})
    from pad import dupes
    vi, vv = dupes.vectors(d, where=f"image_id IN ({','.join(map(str, ids))})",
                           device="cpu")
    vec = dict(zip(vi.tolist(), vv.float().numpy()))
    rows = [r for r in rows if r["id"] in vec and r["rep"] in vec]
    arms = ("rep_caption", "rewritten", "member_caption")
    T = {a: embed.query_text([r[a] for r in rows]) for a in arms}
    M = np.stack([vec[r["id"]] for r in rows])
    R = np.stack([vec[r["rep"]] for r in rows])
    M /= np.linalg.norm(M, axis=1, keepdims=True)
    R /= np.linalg.norm(R, axis=1, keepdims=True)
    pick = {a: ((T[a] * M).sum(1) > (T[a] * R).sum(1)).astype(float) for a in arms}
    ref = [colour_words(r["member_caption"]) for r in rows]
    cf1 = {a: np.array([f1(colour_words(r[a]), w) for r, w in zip(rows, ref)])
           for a in arms[:2]}
    changed = np.array([bool(r["changes"]) for r in rows])
    named = np.array([bool(colour_words(r["rep_caption"])) for r in rows])

    fam = np.array([r["family"] for r in rows])
    uf, inv = np.unique(fam, return_inverse=True)
    groups = [np.flatnonzero(inv == g) for g in range(len(uf))]
    rng = np.random.default_rng(SEED)
    draws = [np.concatenate([groups[g] for g in rng.integers(len(groups), size=len(groups))])
             for _ in range(5000)]

    def ci(x, sel):
        x = x[sel]
        idx = np.flatnonzero(sel)
        pos = np.full(len(rows), -1)
        pos[idx] = np.arange(len(idx))
        bs = [x[pos[i][pos[i] >= 0]].mean() for i in draws if (pos[i] >= 0).any()]
        lo, hi = np.percentile(bs, [2.5, 97.5])
        return f"{x.mean():+.3f} [{lo:+.3f}, {hi:+.3f}]"

    for label, sel in (("all", np.ones(len(rows), bool)),
                       ("a colour name changed", changed),
                       ("changed, rep caption names a colour", changed & named)):
        print(f"\n{label} (n={sel.sum()}, families={len(set(fam[sel]))})")
        for a in arms:
            print(f"  pick {a:15s} {ci(pick[a], sel)}")
        print(f"  pick rewritten - rep_caption    {ci(pick['rewritten'] - pick['rep_caption'], sel)}")
        print(f"  pick rewritten - member_caption {ci(pick['rewritten'] - pick['member_caption'], sel)}")
        for a in arms[:2]:
            print(f"  f1   {a:15s} {ci(cf1[a], sel)}")
        print(f"  f1   rewritten - rep_caption    {ci(cf1['rewritten'] - cf1['rep_caption'], sel)}")


NO_COLOUR = ("Never name a colour or a shade - of the subject, its parts or the "
             "background: colour is recorded elsewhere, and this caption is shared "
             "by recolours of the same drawing. ")


def colourfree():
    """Option C by the prompt route: the rep's merge re-run with the colour
    instruction, through the stage's own `build_prompt` so every other word of
    the prompt is the one `attrs` sends."""
    rows = json.load(open(OUT))
    d = padb.connect()
    reps = sorted({r["rep"] for r in rows})
    db_rows = d.execute(
        "SELECT i.id, i.width, i.height, i.n_colors, i.pixel_scale,"
        " i.alpha_ratio, i.human_medium, s.palette, s.meta, s.artist_text"
        " FROM images i LEFT JOIN image_side s ON s.image_id = i.id"
        f" WHERE i.id IN ({','.join(map(str, reps))})").fetchall()
    tpl = attrs.PROMPT.replace("Write the caption as a plain description",
                               NO_COLOUR + "Write the caption as a plain description")
    assert tpl != attrs.PROMPT
    prompts = [attrs.build_prompt(d, r, template=tpl) for r in db_rows]
    import time
    t = time.time()
    got = {}
    for k, (r, a) in enumerate(zip(db_rows, util.tmap(
            lambda p: attrs.ask(p, schema=attrs.CAPTION_SCHEMA), prompts,
            workers=attrs.PARALLEL))):
        got[r["id"]] = a["caption"]
        if (k + 1) % 50 == 0:
            print(f"  {k + 1}/{len(db_rows)} ({(k + 1) / (time.time() - t) * 60:.0f}/min)",
                  flush=True)
    print(f"{len(got)} reps re-merged colour-free in {time.time() - t:.0f}s", flush=True)
    for r in rows:
        r["colourfree"] = got.get(r["rep"])
    json.dump(rows, open(OUT, "w"), indent=1)


# `strict` also takes what the basic filter leaves (counted over all three
# arms' stripped text: aqua, ochre, amber, -ish, -colored ~20 hits) and the
# value words, which a recolour can change and the basic filter keeps on
# purpose ("dark" 237, "light" 86)
STRICT = ("aqua", "lime", "ochre", "mint", "amber", "rose", "sepia", "crimson",
          "scarlet", "azure", "emerald", "turquoise", "dark", "light", "bright",
          "pale", "lighter", "darker", "vibrant", "muted", "pastel", "deep")


def strip(text, strict=False):
    colour_words("")
    words = COLOUR_WORDS | (set(STRICT) if strict else set())
    pat = r"\b(" + "|".join(sorted(words, key=len, reverse=True)) + r")\b"
    if strict:  # the compound first, or "light-colored" leaves "-colored"
        pat = r"\b[a-z]+(ish|-colou?red|-toned|-hued|-tinted)\b|" + pat
    return re.sub(r"\s+", " ", re.sub(pat, "", text, flags=re.I)).strip()


K = 20          # non-family distractors per member
RELATIVE = 0.98  # copies, recolours and frames sit at p50 0.9898 (§ 13)


def gallery(d, mid):
    """The member's K nearest live images that are not its relatives: no shared
    group, no dupe edge, and under RELATIVE - an unproved copy of the member in
    the gallery is a question no caption can answer."""
    d.execute("SET hnsw.iterative_scan = relaxed_order")
    near = d.execute(
        "SELECT e.image_id, 1 - (e.v <=> (SELECT v FROM emb_image WHERE image_id = ?))"
        "  FROM emb_image e JOIN images i ON i.id = e.image_id AND i.state = 'live'"
        " ORDER BY e.v <=> (SELECT v FROM emb_image WHERE image_id = ?) LIMIT 80",
        (mid, mid)).fetchall()
    kin = {r[0] for r in d.execute(
        "SELECT m2.image_id FROM membership m1 JOIN membership m2 USING (group_id)"
        " WHERE m1.image_id = ?"
        " UNION SELECT b_id FROM dupe_edges WHERE a_id = ?"
        " UNION SELECT a_id FROM dupe_edges WHERE b_id = ?", (mid, mid, mid))}
    out = [i for i, c in near if i != mid and i not in kin and c < RELATIVE]
    return out[:K]


def _ruler(d, rows):
    """content()'s galleries and bootstrap, shared with close(): (rows kept,
    member galleries G, rep galleries GR, ci)."""
    from pad import dupes
    gal = []
    for k, r in enumerate(rows):
        gal.append(gallery(d, r["id"]))
        if (k + 1) % 100 == 0:
            print(f"  gallery {k + 1}/{len(rows)}", flush=True)
    rgal = {rid: gallery(d, rid) for rid in {r["rep"] for r in rows}}
    keep = [i for i, g in enumerate(gal) if len(g) == K and len(rgal[rows[i]["rep"]]) == K]
    rows, gal = [rows[i] for i in keep], [gal[i] for i in keep]
    ids = sorted({r["id"] for r in rows} | {r["rep"] for r in rows}
                 | {i for g in gal + list(rgal.values()) for i in g})
    vi, vv = dupes.vectors(d, where=f"image_id IN ({','.join(map(str, ids))})",
                           device="cpu", live=False)
    vec = dict(zip(vi.tolist(), vv.float().numpy()))
    G = np.stack([np.stack([vec[r["id"]]] + [vec[i] for i in g]) for r, g in zip(rows, gal)])
    G /= np.linalg.norm(G, axis=2, keepdims=True)
    GR = np.stack([np.stack([vec[r["rep"]]] + [vec[i] for i in rgal[r["rep"]]]) for r in rows])
    GR /= np.linalg.norm(GR, axis=2, keepdims=True)
    fam = np.array([r["family"] for r in rows])
    rng = np.random.default_rng(SEED)
    uf, inv = np.unique(fam, return_inverse=True)
    groups = [np.flatnonzero(inv == g) for g in range(len(uf))]
    draws = [np.concatenate([groups[g] for g in rng.integers(len(groups), size=len(groups))])
             for _ in range(5000)]

    def ci(x):
        bs = [x[i].mean() for i in draws]
        lo, hi = np.percentile(bs, [2.5, 97.5])
        return f"{x.mean():+.3f} [{lo:+.3f}, {hi:+.3f}]"
    print(f"\n{len(rows)} members, {len(uf)} families, K={K}, chance {1 / (K + 1):.3f}")
    return rows, G, GR, ci


SOURCES = ("florence2", "wd-tagger")


def sources():
    """The per-image captions the tier-0 stages write for every image, members
    included - the free inputs close() builds on."""
    rows = json.load(open(OUT))
    d = padb.connect()
    ids = sorted({r["id"] for r in rows} | {r["rep"] for r in rows})
    cap = {}
    for i, m, t in d.execute(
            "SELECT image_id, model, text FROM captions WHERE model IN ('florence2', 'wd-tagger')"
            f" AND image_id IN ({','.join(map(str, ids))})"):
        cap[(i, m)] = t
    for r in rows:
        for m in SOURCES:
            r[f"member_{m}"] = cap.get((r["id"], m))
            r[f"rep_{m}"] = cap.get((r["rep"], m))
    json.dump(rows, open(OUT, "w"), indent=1)


REMERGE = """Below is a caption written for a pixel-art image, and the raw output \
of two automatic captioners run on a second image: the same drawing with its \
colours changed. Write the caption for the second image in the style and length \
of the first. Keep what the first caption says unless both captioners of the \
second image contradict it, and add a detail they agree on that it lacks. \
Return only the caption.

Caption of the first image:
{caption}

Second image, florence2:
{florence2}

Second image, wd-tagger:
{tags}"""


def remerge():
    """Idea 5: the member's caption written from text alone - the rep's merge
    plus the member's own tier-0 captions, no image, so a text call (§ 14gx:
    241/min against 62 for vision `attrs`)."""
    rows = json.load(open(OUT))

    def one(r):
        return attrs.ask(REMERGE.format(caption=r["rep_caption"],
                                        florence2=r["member_florence2"],
                                        tags=r["member_wd-tagger"]),
                         schema=None, max_tokens=400).strip()
    todo = [r for r in rows if r["member_florence2"] and r["member_wd-tagger"]]
    import time
    t = time.time()
    for k, (r, text) in enumerate(zip(todo, util.tmap(one, todo, workers=attrs.PARALLEL))):
        r["remerged"] = text
        if (k + 1) % 50 == 0:
            print(f"  {k + 1}/{len(todo)} ({(k + 1) / (time.time() - t) * 60:.0f}/min)",
                  flush=True)
    print(f"{len(todo)} re-merged from text in {time.time() - t:.0f}s", flush=True)
    json.dump(rows, open(OUT, "w"), indent=1)


def _tags(text):
    return [t.strip() for t in (text or "").split(",") if t.strip()]


def close(strict=False):
    """Can a cheap arm close A's lead on the content ruler? Every arm built
    from the rep's merge plus per-member text that already exists."""
    from pad import embed
    rows = [r for r in json.load(open(OUT)) if r.get("remerged")]
    d = padb.connect()
    rows, G, GR, ci = _ruler(d, rows)

    def diff(r, a="member", b="rep"):
        other = set(_tags(r[f"{b}_wd-tagger"]))
        return ", ".join(t for t in _tags(r[f"{a}_wd-tagger"]) if t not in other)
    arms = {
        "A own merge": [r["member_caption"] for r in rows],
        "C filter (rep merge)": [r["rep_caption"] for r in rows],
        "1 C + member tags": [r["rep_caption"] + " " + r["member_wd-tagger"] for r in rows],
        "1b member tags + C": [r["member_wd-tagger"] + ". " + r["rep_caption"] for r in rows],
        "2 C + member florence2": [r["rep_caption"] + " " + r["member_florence2"] for r in rows],
        "3 diff tags + C": [(diff(r) + ". " if diff(r) else "") + r["rep_caption"] for r in rows],
        # a diff tag is often colour re-read as content ("green skin" -> "orc",
        # "colored skin"), which the word filter halves and keeps: drop every
        # tag that names a colour at all and see what the lead was made of
        "3s diff tags, colour tags out + C": [
            (", ".join(t for t in diff(r).split(", ")
                       if t and not colour_words(t) and "colo" not in t) + ". ")
            .lstrip(". ") + r["rep_caption"] for r in rows],
        # its control: the rep's tags the member's tagger did not give, in the
        # same place - if this scores as well, 3 wins by adding tags, not by
        # what the member's tags say
        "3r control: rep-diff tags + C": [(diff(r, "rep", "member") + ". " if diff(r, "rep", "member") else "")
                                          + r["rep_caption"] for r in rows],
        "4 control: rep tags + C": [r["rep_wd-tagger"] + ". " + r["rep_caption"] for r in rows],
        "5 text re-merge": [r["remerged"] for r in rows],
        "member tags alone": [r["member_wd-tagger"] for r in rows],
        "member florence2 alone": [r["member_florence2"] for r in rows],
    }
    tok = embed._text_tokenizer("siglip2")
    for a in ("C filter (rep merge)", "1 C + member tags", "5 text re-merge"):
        n = [len(tok(strip(t, strict))["input_ids"]) for t in arms[a]]
        print(f"  {a:28s} tokens p50 {np.median(n):.0f}, over 64: {np.mean(np.array(n) > 64):.2f}")
    for tower in ("siglip2", "pixel_nouns"):
        hit, mir, T = {}, {}, {}
        for a, texts in arms.items():
            T[a] = embed.query_text([strip(t, strict) for t in texts], tower)
            hit[a] = (np.einsum("nkd,nd->nk", G, T[a]).argmax(1) == 0).astype(float)
        # idea 6, search only (not a string a generator can read): the two
        # texts' vectors averaged, so neither is truncated by the other
        f = T["C filter (rep merge)"] + T["member tags alone"]
        f /= np.linalg.norm(f, axis=1, keepdims=True)
        hit["6 fused C + tags vectors"] = (np.einsum("nkd,nd->nk", G, f).argmax(1) == 0).astype(float)
        print(f"\n{tower} text tower, R@1 of the member, colour words stripped"
              + (" (strict)" if strict else ""))
        for a in hit:
            print(f"  {a:30s} {ci(hit[a])}   - A {ci(hit[a] - hit['A own merge'])}")
        # an arm that wins by fitting the member's vector should not also win
        # on the rep: the same text asked to find the rep among its neighbours
        for a in ("3 diff tags + C", "3s diff tags, colour tags out + C", "3r control: rep-diff tags + C", "5 text re-merge",
                  "6 fused C + tags vectors"):
            print(f"  {a + ' - C':30s} {ci(hit[a] - hit['C filter (rep merge)'])}")
        print(f"  {'3 - 3r':30s} {ci(hit['3 diff tags + C'] - hit['3r control: rep-diff tags + C'])}")
        print("  mirror, R@1 of the rep:")
        for a in ("A own merge", "C filter (rep merge)", "1b member tags + C", "3 diff tags + C",
                  "3r control: rep-diff tags + C", "5 text re-merge"):
            mir[a] = (np.einsum("nkd,nd->nk", GR, T[a]).argmax(1) == 0).astype(float)
            print(f"    {a:28s} {ci(mir[a])}")


def content(strict=False):
    """The content ruler: R@1 of the member among its K nearest non-family
    neighbours, every arm's colour words stripped by the same filter, so A, B
    and C compete on content alone. Chance is 1/(K+1)."""
    from pad import dupes, embed
    rows = [r for r in json.load(open(OUT)) if r.get("rewritten") and r.get("colourfree")]
    d = padb.connect()
    gal = []
    for k, r in enumerate(rows):
        gal.append(gallery(d, r["id"]))
        if (k + 1) % 100 == 0:
            print(f"  gallery {k + 1}/{len(rows)}", flush=True)
    # the mirror: the same two captions asked to find the *rep* among the
    # rep's neighbours. If A's lead is content the member has and the rep
    # lacks it survives; if it is "a merge fits the vector it was written
    # beside" it flips to the rep's merge
    rgal = {rid: gallery(d, rid) for rid in {r["rep"] for r in rows}}
    keep = [i for i, g in enumerate(gal) if len(g) == K and len(rgal[rows[i]["rep"]]) == K]
    rows, gal = [rows[i] for i in keep], [gal[i] for i in keep]
    ids = sorted({r["id"] for r in rows} | {r["rep"] for r in rows}
                 | {i for g in gal + list(rgal.values()) for i in g})
    vi, vv = dupes.vectors(d, where=f"image_id IN ({','.join(map(str, ids))})",
                           device="cpu", live=False)
    vec = dict(zip(vi.tolist(), vv.float().numpy()))

    fam = np.array([r["family"] for r in rows])
    rng = np.random.default_rng(SEED)
    # the floor: a caption from another family, so the bar a caption that
    # says nothing true about this drawing clears
    other = [rows[j]["member_caption"] for j in rng.permutation(len(rows))]
    arms = {"A own merge": [r["member_caption"] for r in rows],
            "B rewritten": [r["rewritten"] for r in rows],
            "C filter (rep merge)": [r["rep_caption"] for r in rows],
            "C prompt (colour-free merge)": [r["colourfree"] for r in rows],
            "floor: other family": other}
    leak = np.mean([bool(colour_words(r["colourfree"])) for r in rows])
    named = np.mean([bool(colour_words(r["rep_caption"])) for r in rows])
    print(f"\n{len(rows)} members, {len(set(fam))} families, K={K}, chance {1 / (K + 1):.3f}")
    print(f"colour words in the rep merge {named:.3f}, in the colour-free merge {leak:.3f}")

    G = np.stack([np.stack([vec[r["id"]]] + [vec[i] for i in g]) for r, g in zip(rows, gal)])
    G /= np.linalg.norm(G, axis=2, keepdims=True)
    GR = np.stack([np.stack([vec[r["rep"]]] + [vec[i] for i in rgal[r["rep"]]]) for r in rows])
    GR /= np.linalg.norm(GR, axis=2, keepdims=True)
    uf, inv = np.unique(fam, return_inverse=True)
    groups = [np.flatnonzero(inv == g) for g in range(len(uf))]
    draws = [np.concatenate([groups[g] for g in rng.integers(len(groups), size=len(groups))])
             for _ in range(5000)]

    def ci(x):
        bs = [x[i].mean() for i in draws]
        lo, hi = np.percentile(bs, [2.5, 97.5])
        return f"{x.mean():+.3f} [{lo:+.3f}, {hi:+.3f}]"

    for tower in ("siglip2", "pixel_nouns"):
        hit = {}
        for a, texts in arms.items():
            T = embed.query_text([strip(t, strict) for t in texts], tower)
            s = np.einsum("nkd,nd->nk", G, T)
            hit[a] = (s.argmax(1) == 0).astype(float)
        print(f"\n{tower} text tower, R@1 of the member, colour words stripped"
              + (" (strict)" if strict else ""))
        for a in arms:
            print(f"  {a:30s} {ci(hit[a])}")
        for a in ("B rewritten", "C filter (rep merge)", "C prompt (colour-free merge)"):
            print(f"  {a + ' - A':30s} {ci(hit[a] - hit['A own merge'])}")
        print(f"  {'C prompt - C filter':30s} {ci(hit['C prompt (colour-free merge)'] - hit['C filter (rep merge)'])}")
        mir = {}
        for a in ("A own merge", "C filter (rep merge)"):
            T = embed.query_text([strip(t, strict) for t in arms[a]], tower)
            mir[a] = (np.einsum("nkd,nd->nk", GR, T).argmax(1) == 0).astype(float)
        print("  mirror, R@1 of the rep among its neighbours:")
        print(f"    {'member merge':28s} {ci(mir['A own merge'])}")
        print(f"    {'rep merge':28s} {ci(mir['C filter (rep merge)'])}")
        print(f"    {'rep merge - member merge':28s} {ci(mir['C filter (rep merge)'] - mir['A own merge'])}")


UNCOLOUR = """Below is a caption written for a pixel-art image. Rewrite it with \
every colour removed: no colour names, shades or colour-derived words, and no \
phrase that only existed to carry a colour ("in shades of ...", "with ... \
accents"). Change nothing else - keep every other detail, its order and the \
wording - and keep it grammatical. Return only the caption.

{caption}"""


def target():
    """Idea 3 as the target the cheap stripper is measured against: the rep's
    merge rewritten colour-free by the LLM, one text call per family."""
    rows = json.load(open(OUT))
    reps = {r["rep"]: r["rep_caption"] for r in rows}
    import time
    t = time.time()
    got = dict(zip(reps, util.tmap(
        lambda c: attrs.ask(UNCOLOUR.format(caption=c), schema=None, max_tokens=400).strip(),
        list(reps.values()), workers=attrs.PARALLEL)))
    print(f"{len(got)} rep merges uncoloured by the LLM in {time.time() - t:.0f}s"
          f" ({len(got) / (time.time() - t) * 60:.0f}/min)", flush=True)
    for r in rows:
        r["llm_uncoloured"] = got[r["rep"]]
    json.dump(rows, open(OUT, "w"), indent=1)


# the residue a cut leaves, as § 14hc counts it: a dangling function word, a
# colour noun with nothing left to modify, an article that no longer agrees
ARTEFACT = re.compile(
    r"\b(?:with|and|of|in|a|an|or|the)\s*(?:and|or|,|\.|tones?|hues?|shades?|colou?rs?"
    r"|palette|scheme|accents)\b|\ba\s+[aeio]\w|\ban\s+[^aeiou\s]\w|^\s*[,.]", re.I)


def _nll(texts):
    """Mean per-token negative log-likelihood under GPT-2 small: a fluency
    reading that is not our own artefact regex."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained("openai-community/gpt2")
    lm = AutoModelForCausalLM.from_pretrained("openai-community/gpt2").eval()
    out = []
    with torch.no_grad():
        for t in texts:
            ids = tok(t, return_tensors="pt").input_ids[:, :512]
            out.append(lm(ids, labels=ids).loss.item())
    return np.array(out)


def phrase():
    """§ 14hc: the phrase-level stripper (`variants.uncoloured`) against the
    word filter § 14hb scored, with the LLM's colour-free rewrite as target."""
    import sacrebleu
    from pad import embed
    rows = [r for r in json.load(open(OUT)) if r.get("llm_uncoloured")]
    word = lambda t: re.sub(r"\s+", " ", variants._COLOUR.sub("", t)).strip()
    own = lambda r: ", ".join(t for t in [x for x in _tags(r["member_wd-tagger"])
                                          if x not in set(_tags(r["rep_wd-tagger"]))]
                              if not colour_words(t) and "colo" not in t.lower())
    pre = lambda r, c: (own(r) + ". " if own(r) else "") + c
    C = {"word": [word(r["rep_caption"]) for r in rows],
         "phrase": [variants.uncoloured(r["rep_caption"]) for r in rows],
         "llm": [r["llm_uncoloured"] for r in rows]}
    # text-level, per family (one rep caption each), against the LLM target
    fam = {}
    for r, w, p, l in zip(rows, C["word"], C["phrase"], C["llm"]):
        fam[r["rep"]] = (w, p, l)
    W, P, L = map(list, zip(*fam.values()))
    print(f"{len(fam)} rep merges")
    print(f"  colour words left   word {np.mean([bool(colour_words(t)) for t in W]):.3f}"
          f"  phrase {np.mean([bool(colour_words(t)) for t in P]):.3f}"
          f"  llm {np.mean([bool(colour_words(t)) for t in L]):.3f}")
    for k, T in (("word", W), ("phrase", P), ("llm", L)):
        n = sum(bool(ARTEFACT.search(t)) for t in T)
        lo, hi = util.ci(n, len(T))
        print(f"  artefacts {k:6s} {n}/{len(T)} [{lo:.3f}, {hi:.3f}]")
    print(f"  identical to the LLM: word {np.mean([w == l for w, l in zip(W, L)]):.3f}"
          f"  phrase {np.mean([p == l for p, l in zip(P, L)]):.3f}")
    chr_w = np.array([sacrebleu.sentence_chrf(w, [l]).score for w, l in zip(W, L)])
    chr_p = np.array([sacrebleu.sentence_chrf(p, [l]).score for p, l in zip(P, L)])
    rng = np.random.default_rng(SEED)
    boot = lambda x: np.percentile([x[rng.integers(len(x), size=len(x))].mean()
                                    for _ in range(5000)], [2.5, 97.5])
    d = chr_p - chr_w
    print(f"  chrF to the LLM     word {chr_w.mean():.1f}  phrase {chr_p.mean():.1f}"
          f"  phrase - word {d.mean():+.2f} {boot(d).round(2)}")
    nll = {k: _nll(T) for k, T in (("word", W), ("phrase", P), ("llm", L))}
    for k in nll:
        print(f"  GPT-2 nll/token {k:6s} {nll[k].mean():.3f}")
    for a, b in (("phrase", "word"), ("llm", "phrase")):
        x = nll[a] - nll[b]
        print(f"  nll {a} - {b} {x.mean():+.3f} {boot(x).round(3)}")
    for tower in ("siglip2", "pixel_nouns"):
        V = {k: embed.query_text(T, tower) for k, T in (("word", W), ("phrase", P), ("llm", L))}
        cw, cp = (V["word"] * V["llm"]).sum(1), (V["phrase"] * V["llm"]).sum(1)
        print(f"  {tower} cos to the LLM: word {cw.mean():.4f} phrase {cp.mean():.4f}"
              f"  phrase - word {(cp - cw).mean():+.4f} {boot(cp - cw).round(4)}")

    # the content ruler, as § 14hb: no strip() on top, each arm's text as built
    rows, G, GR, ci = _ruler(padb.connect(), rows)
    arms = {"A own merge": [strip(r["member_caption"]) for r in rows],
            "C word": [word(r["rep_caption"]) for r in rows],
            "C phrase": [variants.uncoloured(r["rep_caption"]) for r in rows],
            "C llm": [strip(r["llm_uncoloured"]) for r in rows],
            "3s word (§ 14hb)": [pre(r, word(r["rep_caption"])) for r in rows],
            "3s phrase (built)": [pre(r, variants.uncoloured(r["rep_caption"])) for r in rows],
            "3s llm": [pre(r, strip(r["llm_uncoloured"])) for r in rows]}
    for tower in ("siglip2", "pixel_nouns"):
        hit = {}
        for a, texts in arms.items():
            T = embed.query_text(texts, tower)
            hit[a] = (np.einsum("nkd,nd->nk", G, T).argmax(1) == 0).astype(float)
        print(f"\n{tower} text tower, R@1 of the member")
        for a in hit:
            print(f"  {a:22s} {ci(hit[a])}")
        for a, b in (("C phrase", "C word"), ("C llm", "C phrase"),
                     ("3s phrase (built)", "3s word (§ 14hb)"), ("3s llm", "3s phrase (built)"),
                     ("3s phrase (built)", "A own merge")):
            print(f"  {a + ' - ' + b:40s} {ci(hit[a] - hit[b])}")


# § 14hd: the colour vocabulary the leak count reads. § 14hc counted leaks
# with the stripper's own 27 words, so its "0 left" could not be anything else.
HUES = ("aqua", "aquamarine", "auburn", "azure", "blond", "blonde", "burgundy",
        "cerulean", "chartreuse", "crimson", "fuchsia", "indigo", "khaki", "lilac",
        "mauve", "ochre", "scarlet", "sepia", "turquoise", "vermilion")
AMBIGUOUS = ("amber", "bronze", "copper", "coral", "emerald", "ivory", "jade", "lime",
             "mint", "rose", "ruby", "rust", "sapphire")
# the residue the § 14hc reading named, which ARTEFACT does not see
RESIDUE = re.compile(
    r"\b(?:is|are|was|were)\s*(?:[,.;]|and\b|$)|\b(?:rendered|colou?red|painted|tinted)\s*[.;]"
    r"|\b(?:accented|dominated|highlighted)\s+by\s*[,.;]", re.I)


def _v1():
    """`variants.uncoloured` as § 14hc scored it (b62acf2), for the paired arm."""
    import subprocess
    src = subprocess.check_output(["git", "show", "b62acf2:pad/variants.py"], text=True)
    ns = {"re": re}
    exec(src[src.index("COLOUR_WORDS = frozenset"):src.index("def family_text")], ns)
    return ns["uncoloured"]


CARRIER = {"tone", "tones", "hue", "hues", "shade", "shades", "color", "colors", "colour",
           "colours", "coloring", "colouring", "palette", "scheme", "accent", "accents",
           "highlight", "highlights"}
PARTICIPLE = {"rendered", "colored", "coloured", "painted", "tinted", "shaded", "dyed"}
TIDY = [(re.compile(p, re.I), r) for p, r in (
    (r"\b(?:and|or|with|of|in|featuring)\s+(?=(?:and|or)\b|[,.;])", ""),
    (r"\s+([,.;])", r"\1"), (r",\s*(?=[,.;])", ""),
    (r"\b(?:a|an)\s+(?=(?:and|or|with)\b|[,.;])", ""), (r"^\s*[,.;]\s*", ""))]


def spacy_strip(text, _nlp=[]):
    """The parse-based challenger: drop a colour, then whatever in the tree
    existed only to carry it - an emptied carrier noun ("accents"), its
    preposition, a copula left with no predicate, a colouring participle."""
    if not _nlp:
        import spacy
        _nlp.append(spacy.load("en_core_web_sm"))
    doc = _nlp[0](text)
    V = variants.COLOUR_WORDS
    shade = set(re.findall(r"[a-z]+", variants._SHADE))
    col = lambda t: (t.lower_ in V or t.lower_.endswith("s") and t.lower_[:-1] in V
                     or t.lower_.endswith("ish") and t.lower_[:-3] in V)
    drop = set()
    for t in doc:
        if col(t):
            drop.add(t.i)
            drop.update(c.i for c in t.children if c.lower_ in shade or c.dep_ == "advmod")
            j = t.i - 1
            while j >= 0 and (doc[j].lower_ in shade or doc[j].text == "-"):
                drop.add(j)
                j -= 1
            if t.i + 2 < len(doc) and doc[t.i + 1].text == "-" and doc[t.i + 2].lower_.endswith("ed"):
                drop.update({t.i + 1, t.i + 2})     # blue-haired, red-colored
    for _ in range(2):  # "red and gold", "red, white, and blue"
        for t in doc:
            if t.dep_ in ("cc", "punct") and t.i - 1 in drop and t.i + 1 < len(doc) and (
                    t.i + 1 in drop or doc[t.i + 1].dep_ == "cc" and t.i + 2 in drop):
                drop.add(t.i)
    gone = lambda t: t.i in drop
    for _ in range(3):
        for t in doc:
            if gone(t):
                continue
            kids = list(t.children)
            # a carrier noun whose colour is gone goes too, keeping a conjunct -
            # not an object or subject, or its verb is left with nothing
            if t.lower_ in CARRIER and t.dep_ not in ("dobj", "nsubj", "nsubjpass") and any(gone(d) for d in t.subtree if d is not t):
                keep = {d.i for c in kids if c.dep_ == "conj" for d in c.subtree}
                drop.update(d.i for d in t.subtree if d.i not in keep)
                drop.update(c.i for c in kids if c.dep_ == "cc")
            # a preposition with its object gone
            elif t.dep_ == "prep" and any(c.dep_ == "pobj" for c in kids) and all(
                    gone(c) for c in kids if c.dep_ == "pobj"):
                conj = [d for c in kids if c.dep_ == "pobj" for d in c.children
                        if d.dep_ == "conj" and not gone(d)]
                if conj:   # "with red accents and boots" -> "with boots"
                    drop.update(d.i for c in kids if c.dep_ == "pobj" for d in c.children
                                if d.dep_ == "cc")
                else:
                    drop.update(d.i for d in t.subtree)
                    if t.i > 0 and doc[t.i - 1].text == ",":
                        drop.add(t.i - 1)
            # a copula whose predicate is gone
            elif t.lemma_ == "be" and any(c.dep_ in ("acomp", "attr") for c in kids) and all(
                    gone(c) for c in kids if c.dep_ in ("acomp", "attr")):
                drop.add(t.i)
                drop.update(c.i for c in kids if c.dep_ in ("advmod", "cc"))
                if t.dep_ == "conj" and t.i > 0 and doc[t.i - 1].dep_ == "cc":
                    drop.add(t.i - 1)
            # a participle that only said how it was coloured
            elif t.lower_ in PARTICIPLE and t.dep_ in ("acl", "amod", "advcl", "conj") and any(
                    gone(c) for c in kids) and all(gone(c) or c.dep_ == "punct" for c in kids):
                drop.add(t.i)
                if t.i > 0 and doc[t.i - 1].text == ",":
                    drop.add(t.i - 1)
    out = []
    for t in doc:
        if gone(t):
            continue
        w = t.text
        if out and not out[-1][-1].isspace() and t.i > 0 and gone(doc[t.i - 1]) and not t.is_punct:
            out[-1] += " "    # "view, rendered in red against" lost its space
        if t.lower_ in ("a", "an") and t.i + 1 in drop:  # the article agrees with what follows now
            nxt = next((d for d in doc[t.i + 1:] if not gone(d)), None)
            if nxt is not None:
                vowel = re.match(r"[aeio]|u(?!ni|s[aeu])", nxt.lower_)
                w = w[0] + ("n" if vowel else "")
        out.append(w + t.whitespace_)
    text = "".join(out)
    for p, r in TIDY:
        text = p.sub(r, text)
    return re.sub(r"\s+", " ", text).strip()


def _cola(texts):
    """Mean P(acceptable) over a text's sentences under a CoLA classifier: a
    second fluency judge that is neither GPT-2 nor our own regex."""
    from transformers import pipeline
    clf = pipeline("text-classification", model="textattack/roberta-base-CoLA",
                   device="cpu", top_k=None)
    sents = [[s for s in re.split(r"(?<=[.!?])\s+", t) if s] or [t] for t in texts]
    flat = [s for ss in sents for s in ss]
    p = [next(x["score"] for x in o if x["label"] == "LABEL_1")
         for o in clf(flat, batch_size=32, truncation=True)]
    out, k = [], 0
    for ss in sents:
        out.append(np.mean(p[k:k + len(ss)]))
        k += len(ss)
    return np.array(out)


HELDOUT = Path(__file__).with_name("recolour_caption_heldout.json")


def heldout(n=1000):
    """Rep merges of variant families outside § 14hb's sample: the residue
    rules were written while reading that sample, so they are judged here."""
    if HELDOUT.exists():
        return json.load(open(HELDOUT))
    seen = {r["rep"] for r in json.load(open(OUT))}
    d = padb.connect()
    d.execute("SELECT setseed(0.17)")
    got = [t for i, t in d.execute(
        "SELECT g.rep, c.text FROM groups g JOIN captions c ON c.image_id = g.rep"
        " AND c.model = 'merged' WHERE g.kind = 'variant' ORDER BY g.rep").fetchall()
           if i not in seen]
    got = [got[i] for i in np.random.default_rng(SEED).choice(len(got), n, replace=False)]
    json.dump(got, open(HELDOUT, "w"), indent=1)
    return got


def improve():
    """§ 14hd: the regex with the residue rules (current `variants.uncoloured`)
    and a spaCy parse, against § 14hc's cut - text judged on a held-out
    sample, content on § 14hb's ruler."""
    from pad import embed
    v1 = _v1()
    word = lambda t: re.sub(r"\s+", " ", variants._COLOUR.sub("", t)).strip()
    arms = {"word": word, "v1": v1, "v2": variants.uncoloured, "spacy": spacy_strip}
    rng = np.random.default_rng(SEED)
    boot = lambda x: np.percentile([x[rng.integers(len(x), size=len(x))].mean()
                                    for _ in range(5000)], [2.5, 97.5])
    hue = re.compile(r"\b(?:" + "|".join(HUES) + r")\b", re.I)
    amb = re.compile(r"\b(?:" + "|".join(AMBIGUOUS) + r")\b", re.I)
    rows = json.load(open(OUT))
    fam = {r["rep"]: r for r in rows}
    sets = {"heldout": {"orig": heldout()},
            "14hb": {"orig": [r["rep_caption"] for r in fam.values()]}}
    sets["14hb"]["llm"] = [r["llm_uncoloured"] for r in fam.values()]
    sets["14hb"]["v2(llm)"] = [variants.uncoloured(r["llm_uncoloured"]) for r in fam.values()]
    for name, S in sets.items():
        for a, f in arms.items():
            S[a] = [f(t) for t in S["orig"]]
        n = len(S["orig"])
        print(f"\n{name}: {n} rep merges")
        nll = {a: _nll(T) for a, T in S.items()}
        cola = {a: _cola(T) for a, T in S.items()}
        # a word the cut took that names no colour and carries none: what
        # over-deletion costs ("accents on its head and shoulders" -> nothing)
        from collections import Counter
        free = set(variants.COLOUR_WORDS) | set(HUES) | set(re.findall(r"[a-z]+", variants._SHADE)) \
            | set(re.findall(r"[a-z]+", variants._NOUNS)) | CARRIER | PARTICIPLE | {
            "a", "an", "the", "and", "or", "with", "in", "of", "by", "is", "are", "using",
            "featuring", "color", "colour", "colors", "colored", "dominated", "accented"}
        bag = lambda t: Counter(w for w in re.findall(r"[a-z]+", t.lower())
                                if w not in free and w.rstrip("s") not in free
                                and not (w.endswith("ish") and w[:-3] in free))
        for a, T in S.items():
            flag = lambda rx: sum(bool(rx.search(t)) for t in T)
            lost = np.mean([sum((bag(o) - bag(t)).values()) for o, t in zip(S["orig"], T)])
            print(f"  {a:8s} ARTEFACT {flag(ARTEFACT) / n:.3f}  RESIDUE {flag(RESIDUE) / n:.3f}"
                  f"  basic colour {np.mean([bool(variants._COLOUR.search(t)) for t in T]):.3f}"
                  f"  hue {flag(hue) / n:.3f}  ambiguous {flag(amb) / n:.3f}"
                  f"  words {np.mean([len(t.split()) for t in T]):.1f}  content lost {lost:.2f}"
                  f"  GPT-2 {nll[a].mean():.3f}  CoLA {cola[a].mean():.3f}")
        for a, b in (("v1", "word"), ("v2", "v1"), ("spacy", "v1"), ("spacy", "v2")):
            x, y = nll[a] - nll[b], cola[a] - cola[b]
            lo, hi = util.ci(sum(p != q for p, q in zip(S[a], S[b])), n)
            print(f"  {a} - {b}: GPT-2 {x.mean():+.3f} {boot(x).round(3)}"
                  f"  CoLA {y.mean():+.4f} {boot(y).round(4)}"
                  f"  texts differ {np.mean([p != q for p, q in zip(S[a], S[b])]):.3f} [{lo:.3f}, {hi:.3f}]")
        if name == "heldout":
            diff = [(o, x, p, q) for o, x, p, q in zip(S["orig"], S["v1"], S["v2"], S["spacy"])
                    if p != q or p != x]
            for o, x, p, q in diff[25:50]:   # [:25] were read while writing v2's last rules
                print(f"\n  ORIG  {o}\n  V1    {x}\n  V2    {p}\n  SPACY {q}")

    own = lambda r: ", ".join(t for t in [x for x in _tags(r["member_wd-tagger"])
                                          if x not in set(_tags(r["rep_wd-tagger"]))]
                              if not colour_words(t) and "colo" not in t.lower())
    rows, G, GR, ci = _ruler(padb.connect(), rows)
    for tower in ("siglip2", "pixel_nouns"):
        hit = {}
        for a, f in arms.items():
            texts = [(own(r) + ". " if own(r) else "") + f(r["rep_caption"]) for r in rows]
            T = embed.query_text(texts, tower)
            hit[a] = (np.einsum("nkd,nd->nk", G, T).argmax(1) == 0).astype(float)
        hit["A"] = (np.einsum("nkd,nd->nk", G, embed.query_text(
            [strip(r["member_caption"]) for r in rows], tower)).argmax(1) == 0).astype(float)
        print(f"\n{tower} text tower, R@1 of the member (3s: own diff tags + rep merge)")
        for a in hit:
            print(f"  {a:8s} {ci(hit[a])}")
        for a, b in (("v2", "v1"), ("spacy", "v1"), ("spacy", "v2"), ("v2", "A")):
            print(f"  {a + ' - ' + b:14s} {ci(hit[a] - hit[b])}")


if __name__ == "__main__":
    {"prep": prep, "rewrite": rewrite, "score": score, "colourfree": colourfree,
     "content": content, "sources": sources, "remerge": remerge,
     "close": close, "target": target, "phrase": phrase,
     "improve": improve}[sys.argv[1]](*sys.argv[2:3] and [True])
