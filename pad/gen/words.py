"""Every word into the model (todo 222 part B): a row's caption as text, composed afresh each visit, read by a small
frozen LLM whose per-token states join one3's trunk as tokens of their own (one3.Net with arch.words). The pooled
SigLIP2 vector this replaces summed a caption's parts into one token, so word order, counts and which colour went
with which thing were gone before the net saw them.

The encoder follows what recent text-to-image models at this size share: a decoder LLM's hidden states, not a
contrastive tower's pooled output (Sana reads Gemma-2-2B's, arXiv 2410.10629; SeFi-Image Qwen3-VL's LM,
arXiv 2606.22568), each layer's states normalised and then averaged over layers, which beat any single layer
(arXiv 2506.08210). It runs on the batch each step: the composition changes every visit, and states for ~3M rows
would be ~300 GB.

A row's parts: its own caption (probes/palette/v3_captions.py, written from its own pixels) and its tags (the noun
head on its own SigLIP2 vector, as one3.Data.caption read them). Each is kept at KEEP, at least one, so a terse
typed prompt stays in distribution; guidance drops the whole caption elsewhere (Train.sig_drop)."""
import os
import re

import numpy as np

ENC = "Qwen/Qwen3-0.6B"
WMAX = 96      # tokens a caption: a ~35-word caption is ~45, the tags part ~20
BUCKET = 32    # a batch's word length is padded up to a multiple: three shapes, each its own static torch.compile graph
               # (on any length the dynamic graph's backward failed a stride check, 2026-12-18)
KEEP = (0.9, 0.4)  # caption, tags: the caption is the deploy input; the tags a terse prompt's stand-in

# Every image is pixel art, so naming the medium says nothing about the one in hand. The captioner is told not to
# (captioner_bakeoff.prompt), and 1-3% of its captions still call a thing "pixelated" (19 of q4's 700 in the
# bake-off); an older prompt left it in 63-86%. It is taken out here, on the cache's side, so the raw captions on HF
# keep what the captioner wrote
_MED = r"(?:pixel(?:l)?ated|pixel[- ]art(?:work)?|\d+-bit|low[- ]res(?:olution)?)"
_STRIP = [re.compile(p, re.I) for p in (
    rf"^(?:an? )?{_MED}(?: image| picture| depiction)? of ",                  # "Pixel art of a red car"
    rf",?\s*(?:(?:both|all|each) )?(?:rendered |drawn |shown )?in (?:an? )?{_MED}(?: detail| style| form)?\b",
    rf",\s*{_MED}\b(?=\s)",            # "A green, pixelated creature"
    rf"\b{_MED}(?:,\s*|\s+)(?=\w)",    # "A pixelated house", "pixelated, red"
    rf"\s*,?\s*\b{_MED}\b")]            # what is left, as at the end of a sentence


def _article(m):
    a = "an" if m[2].lower() in "aeiou" else "a"
    return f"{a.capitalize() if m[1][0].isupper() else a} {m[2]}"


def strip_medium(s):
    """-> S with the words that name the medium taken out; where one was, the article before the next word and the
    spacing are mended (only there: "a unicorn" elsewhere stays as written)"""
    t = s
    for rx in _STRIP:
        t = rx.sub("", t)
    if t == s:
        return s
    t = re.sub(r"\b(an?) (\w)", _article, re.sub(r"\s{2,}", " ", t), flags=re.I).strip()
    return t[:1].upper() + t[1:]


def compose(cap, tags, rng):
    """-> the visit's caption text: CAP (a sentence) and TAGS (nouns, likeliest first), each part the row has kept at
    KEEP, at least one, in that order; '' when it has neither"""
    parts = [cap, ", ".join(tags) + "." if len(tags) else ""]
    have = [i for i, p in enumerate(parts) if p]
    if not have:
        return ""
    kept = [i for i in have if rng.random() < KEEP[i]] or [have[rng.integers(len(have))]]
    return " ".join(parts[i] for i in kept)


class Encoder:
    """The frozen LLM: texts -> (b, n, width) per-token states, n the batch's longest rounded up to BUCKET (<= WMAX;
    at least FLOOR, which --fit's trial sets to WMAX so it measures the longest batch), padding and empty texts as
    zero rows, which is how one3.Net tells a word from none (a real token's averaged layer norm is never
    the zero vector). fp16 on a card (a T4 has no fast bf16), fp32 on the CPU"""

    def __init__(s, dev, repo=ENC, wmax=WMAX):
        import torch
        from transformers import AutoModel, AutoTokenizer
        s.dt = torch.float16 if dev == "cuda" else torch.bfloat16  # the CPU's half: tests and smokes beside a bench
        s.m = AutoModel.from_pretrained(repo, dtype=s.dt).to(dev).eval().requires_grad_(False)
        s.tok = AutoTokenizer.from_pretrained(repo)
        s.tok.padding_side = "right"  # causal: a real token never reads a pad to its right
        s.dev, s.wmax, s.width, s.floor = dev, wmax, s.m.config.hidden_size, 0

    def __call__(s, texts):
        import torch
        import torch.nn.functional as F
        b = len(texts)
        on = [i for i, t in enumerate(texts) if t]
        if not on:
            return torch.zeros(b, s.length(1), s.width, device=s.dev, dtype=torch.float16)
        x = s.tok([texts[i] for i in on], padding=True, truncation=True, max_length=s.wmax,
                  return_tensors="pt").to(s.dev)
        with torch.no_grad():
            hs = s.m(**x, output_hidden_states=True).hidden_states[1:]  # each block's output; [0] is the embedding
            h = sum(F.layer_norm(v.float(), v.shape[-1:]) for v in hs) / len(hs)
        h = h * x["attention_mask"][..., None]
        out = torch.zeros(b, s.length(h.shape[1]), s.width, device=s.dev, dtype=torch.float16)
        out[on, :h.shape[1]] = h.half()
        return out

    def length(s, n):
        return min(s.wmax, max(s.floor, -(-n // BUCKET) * BUCKET))


class Captions:
    """v3_captions.py's cache: each captioned row's caption, medium words stripped. caps.npz: rows (n,) sorted,
    off (n + 1,), blob (utf-8 bytes); a row's text is blob[off[i]:off[i + 1]]. The captioner runs for days and a run
    starts before it ends, so the cache grows under the run: whoever merges new captions swaps the file in whole
    (a rename), and reload() reads it again. A missing file is a cache with no captions yet"""

    def __init__(s, path):
        s.path, s.mtime = path, None
        s.rows, s.off, s.blob = np.zeros(0, np.int64), np.zeros(1, np.int64), b""
        s.reload()

    def reload(s):
        """-> whether the file changed since it was last read, reading it again if so"""
        m = os.path.getmtime(s.path) if os.path.exists(s.path) else None
        if m == s.mtime:
            return False
        if m is not None:
            z = np.load(s.path)
            s.rows, s.off, s.blob = z["rows"], z["off"], z["blob"].tobytes()
        s.mtime = m
        return True

    def __len__(s):
        return len(s.rows)

    def _find(s, rows):
        rows = np.asarray(rows)
        if not len(s.rows):
            return np.zeros(rows.shape, np.int64), np.zeros(rows.shape, bool)
        i = np.searchsorted(s.rows, rows).clip(max=len(s.rows) - 1)
        return i, s.rows[i] == rows

    def has(s, rows):
        return s._find(rows)[1]

    def get(s, rows):
        """-> [text], '' for a row without one"""
        i, ok = s._find(rows)
        return [s.blob[s.off[j]:s.off[j + 1]].decode() if k else "" for j, k in zip(i, ok)]


def build(caps, out):
    """{row: raw caption} -> OUT (caps.npz), medium words stripped"""
    rows = np.array(sorted(caps), np.int64)
    enc = [strip_medium(caps[r]).encode() for r in rows]
    off = np.concatenate([[0], np.cumsum([len(e) for e in enc])]).astype(np.int64)
    tmp = f"{out}.part"
    with open(tmp, "wb") as fh:  # written aside and renamed: a run or an upload reading OUT sees either file whole
        np.savez_compressed(fh, rows=rows, off=off, blob=np.frombuffer(b"".join(enc), np.uint8))
    os.replace(tmp, out)


def siglip_text(texts, batch=64):
    """-> (n, 1152) SigLIP2 text vectors of TEXTS (unit; zero for ''), on the CPU, as pad.gen.siglip.Text pads them:
    the eval's caption-following read compares a draw's image vector with its caption's (one3.follow), and the words
    path gives a caption as text where the vector path gave its vector"""
    import torch
    import torch.nn.functional as F
    from transformers import AutoTokenizer, Siglip2TextModel

    from pad.gen.siglip import REPO
    if not hasattr(siglip_text, "m"):
        siglip_text.m = Siglip2TextModel.from_pretrained(REPO).eval().requires_grad_(False)
        siglip_text.tok = AutoTokenizer.from_pretrained(REPO)
    out = np.zeros((len(texts), siglip_text.m.config.hidden_size), np.float32)
    on = [i for i, t in enumerate(texts) if t]
    for j in range(0, len(on), batch):
        ix = on[j:j + batch]
        x = siglip_text.tok([texts[i] for i in ix], padding="max_length", max_length=64, truncation=True,
                            return_tensors="pt")
        with torch.no_grad():
            out[ix] = F.normalize(siglip_text.m(**x).pooler_output.float(), dim=-1).numpy()
    return out
