"""Which captioner should describe the ~0.95M whole images that have no florence2 (owner 2026-12-12)?

Each model captions N held whole rows that have no description in text2 (no florence2 at all), drawn from the v3
data itself (index map + palette, alpha over white, NEAREST up to the largest integer factor within 768 px), so it
runs anywhere the data is, no store needed. Per model: img/s and peak VRAM, the batch timed after one warm-up batch;
then text -> image retrieval among the N rows (v3_f2_reject.py's scoring): the base caption (title 1, view .3, idf
tags 1, author .5) against base + 1.5 x the generated description, and the description alone. SigLIP2's text tower
reads 64 tokens, so a model is asked for a short description (MAX_NEW) and florence2 is also run at the store's 200.
Captions go to OUT/<model>.json for a look.

    .venv/bin/python probes/palette/v3_capgen.py --models f2l200,f2l,f2b,qwen2b,lfm450,smol256 [--n 512]
"""
import argparse
import json
import os
import time
import zlib

import numpy as np

R, OUT, MAX_NEW = "scratchpad/v3", "scratchpad/v3_capgen", 72
ASK = "Describe this pixel art image in two short sentences: what it shows, its main colours and its layout."
# name -> (repo, kind, max_new_tokens); kind f2 is Florence-2's task-token path, chat any image-text-to-text model
MODELS = {
    "f2l200": ("florence-community/Florence-2-large", "f2", 200),  # the store's setting
    "f2l": ("florence-community/Florence-2-large", "f2", MAX_NEW),
    "f2b": ("florence-community/Florence-2-base", "f2", MAX_NEW),
    "qwen2b": ("Qwen/Qwen3-VL-2B-Instruct", "chat", MAX_NEW),
    "lfm450": ("LiquidAI/LFM2-VL-450M", "chat", MAX_NEW),
    "lfm16": ("LiquidAI/LFM2-VL-1.6B", "chat", MAX_NEW),
    "smol256": ("HuggingFaceTB/SmolVLM-256M-Instruct", "chat", MAX_NEW),
}


def rows_and_images(n, seed=0):
    """-> (rows, [PIL RGB]) n held whole rows whose source has no description in text2"""
    from PIL import Image

    from pad.gen.one3 import render
    z, s = np.load(f"{R}/text2.npz"), np.load(f"{R}/side.npz")
    kind, ix = np.load(f"{R}/kind.npy", mmap_mode="r"), np.load(f"{R}/index.npy", mmap_mode="r")
    pals, blob = np.load(f"{R}/pals.npy", mmap_mode="r"), np.memmap(f"{R}/maps.bin", np.uint8, "r")
    U = len(z["img"])
    has_d = np.zeros(U, bool)
    has_d[np.repeat(np.arange(U), np.diff(z["off"]))[z["part"] == 2]] = True
    row_img, held = s["row_img"], s["held2"]
    cand = np.flatnonzero(held & (kind[:] == 0) & ~(s["rej"][row_img] >= 0.5))
    cand = cand[~has_d[row_img[cand]] & (np.diff(z["off"])[row_img[cand]] > 0)]
    rows = np.sort(np.random.default_rng(seed).choice(cand, n, replace=False))
    ims = []
    for r in rows:
        o, m, h, w = ix[r]
        a = np.frombuffer(zlib.decompress(blob[o:o + m]), np.uint8).reshape(h, w)
        rgba = render(a, pals[r].astype(np.int64), h, w)[1].astype(np.float32)
        al = rgba[..., 3:] / 255
        rgb = (rgba[..., :3] * al + 255 * (1 - al)).astype(np.uint8)
        f = max(1, 768 // max(h, w))
        ims.append(Image.fromarray(rgb).resize((w * f, h * f), Image.NEAREST))
    return rows, ims


def caption(name, ims, batch):
    """-> (captions, img/s, peak GB)"""
    import torch
    repo, kind, max_new = MODELS[name]
    if kind == "f2":
        from transformers import AutoProcessor, Florence2ForConditionalGeneration
        m = Florence2ForConditionalGeneration.from_pretrained(repo, dtype=torch.float16).cuda().eval()
        proc, task = AutoProcessor.from_pretrained(repo), "<MORE_DETAILED_CAPTION>"

        def run(ch):
            b = proc(text=[task] * len(ch), images=ch, return_tensors="pt", padding=True).to("cuda", torch.float16)
            out = m.generate(**b, max_new_tokens=max_new, num_beams=1, do_sample=False)
            return [proc.post_process_generation(t, task=task, image_size=im.size)[task].replace("<pad>", "").strip()
                    for im, t in zip(ch, proc.batch_decode(out, skip_special_tokens=False))]
    else:
        from transformers import AutoModelForImageTextToText, AutoProcessor
        m = AutoModelForImageTextToText.from_pretrained(repo, dtype=torch.bfloat16).cuda().eval()
        proc = AutoProcessor.from_pretrained(repo, padding_side="left")
        msg = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": ASK}]}]
        prompt = proc.apply_chat_template(msg, add_generation_prompt=True)

        def run(ch):
            # a chat model's image tokens scale with the image: 256 px long side is 64 tokens for Qwen3-VL
            ch = [im.resize((max(1, im.width * 256 // max(im.size)), max(1, im.height * 256 // max(im.size))),
                            0) for im in ch]
            b = proc(text=[prompt] * len(ch), images=[[im] for im in ch], return_tensors="pt", padding=True).to("cuda")
            out = m.generate(**b, max_new_tokens=max_new, do_sample=False)
            return [t.strip() for t in proc.batch_decode(out[:, b["input_ids"].shape[1]:], skip_special_tokens=True)]
    with torch.inference_mode():
        caps = run(ims[:batch])  # warm-up, kept
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        t0 = time.time()
        for c in range(batch, len(ims), batch):
            caps += run(ims[c:c + batch])
        torch.cuda.synchronize()
    rate = (len(ims) - batch) / (time.time() - t0)
    del m
    torch.cuda.empty_cache()
    return caps, rate, torch.cuda.max_memory_allocated() / 2 ** 30


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", default="f2l200,f2l,f2b,qwen2b,lfm450,smol256")
    ap.add_argument("--n", type=int, default=512)
    ap.add_argument("--batch", type=int, default=16)
    a = ap.parse_args()
    import torch
    import torch.nn.functional as F
    from transformers import AutoModel, AutoTokenizer

    from pad.gen.siglip import REPO
    os.makedirs(OUT, exist_ok=True)
    rows, ims = rows_and_images(a.n)
    z, s = np.load(f"{R}/text2.npz"), np.load(f"{R}/side.npz")
    vecs, sig = np.load(f"{R}/text2_vecs.npy", mmap_mode="r"), np.load(f"{R}/sig.npy", mmap_mode="r")
    off, seg, part, w = z["off"], z["seg"], z["part"], z["w"].astype(np.float32)
    base = np.zeros((len(rows), vecs.shape[1]), np.float32)
    for i, r in enumerate(rows):  # title 1, view .3, idf tags 1, author .5 (v3_cap_mix's best, no desc here)
        u = s["row_img"][r]
        sl = slice(off[u], off[u + 1])
        for k, c in ((0, 1), (1, .3), (3, 1), (4, .5)):
            j = part[sl] == k
            if j.any():
                base[i] += c * (w[sl][j, None] * vecs[seg[sl][j]].astype(np.float32)).sum(0) / w[sl][j].sum()
    V = np.asarray(sig[rows], np.float32)
    V /= np.linalg.norm(V, axis=1, keepdims=True)

    def score(T):
        T = T / np.maximum(np.linalg.norm(T, axis=1, keepdims=True), 1e-9)
        S = V @ T.T
        rt = (S > S.diagonal()[None, :]).sum(0)
        return (rt == 0).mean(), (rt < 5).mean()

    tm = AutoModel.from_pretrained(REPO, dtype=torch.bfloat16).text_model.cuda().eval()
    tok = AutoTokenizer.from_pretrained(REPO)

    @torch.no_grad()
    def enc(strs):
        x = tok(strs, padding="max_length", max_length=64, truncation=True, return_tensors="pt")
        return np.concatenate([F.normalize(tm(input_ids=x["input_ids"][c:c + 256].cuda()).pooler_output.float(), dim=-1)
                               .cpu().numpy() for c in range(0, len(strs), 256)])

    print(f"{len(rows)} held whole rows without a description; chance top1 {1 / len(rows):.3f}", flush=True)
    print(f"{'model':>8} {'img/s':>6} {'GB':>5} {'base t1/t5':>11} {'+desc t1/t5':>12} {'alone t1/t5':>12} "
          f"{'words':>5}", flush=True)
    b1, b5 = score(base)
    for name in a.models.split(","):
        try:
            caps, rate, gb = caption(name, ims, a.batch)
        except Exception as e:  # one model's load or API failure should not cost the others
            print(f"{name:>8} failed: {type(e).__name__}: {str(e)[:200]}", flush=True)
            torch.cuda.empty_cache()
            continue
        json.dump({int(r): c for r, c in zip(rows, caps)}, open(f"{OUT}/{name}.json", "w"), indent=0)
        D = enc([c or "." for c in caps])
        p1, p5 = score(base + 1.5 * D)
        d1, d5 = score(D)
        print(f"{name:>8} {rate:6.1f} {gb:5.1f} {b1:5.3f}/{b5:.3f} {p1:6.3f}/{p5:.3f} {d1:6.3f}/{d5:.3f} "
              f"{np.mean([len(c.split()) for c in caps]):5.0f}", flush=True)


if __name__ == "__main__":
    main()
