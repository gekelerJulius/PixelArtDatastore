"""The captioner bake-off of todo 222: which captioner writes the ~25-35-word caption every v3 row gets from its own
pixels. 500 held windows and 200 held whole images without a description, captioned by Qwen3.5-2B with and without
the noun head's tags in the prompt, then Qwen3-VL-4B, the bar (todo 222's cut lineup; the older Qwen3-VL-2B and
florence2 arms stay runnable). Three readings:
- CLIP B/32 retrieval of the own image within its kind (§ 14kp's ruler; not SigLIP, whose head wrote the tags);
- nouns a caption names that the image does not show, by § 14fr's question to Qwen3-VL-8B (no arm's author);
- img/min on the card, with its utilisation beside it.

    # CPU: pick the rows, fill their bytes from HF, render, tag (HF_TOKEN may be the proxy's placeholder)
    env -u PYTHONPATH PYTHONPATH=. .venv/bin/python probes/palette/captioner_bakeoff.py prep --data V3 --out DIR
    # card (vLLM for Qwen on compute capability 8+, --engine hf on a T4 such as Kaggle's), one arm a process;
    # --first 50 is the kill-gate
    PYTHONPATH=. python probes/palette/captioner_bakeoff.py caption --dir DIR --arm q2n [--first 50]
    env -u PYTHONPATH PYTHONPATH=. .venv/bin/python probes/palette/captioner_bakeoff.py claims --dir DIR   # spaCy nouns
    PYTHONPATH=. python probes/palette/captioner_bakeoff.py judge --dir DIR                                  # card
    env -u PYTHONPATH PYTHONPATH=. .venv/bin/python probes/palette/captioner_bakeoff.py score --dir DIR
"""
import argparse
import json
import os
import sys
import threading
import time
import zlib
from pathlib import Path

import numpy as np

REPO, PART = "slasher366/pad-data", 471859200  # v3's big files sit on HF in 450 MiB parts
N_WIN, N_WHOLE, SEED = 500, 200, 0
MAX_WORDS = 35
# A static batch decodes as long as its longest caption, so the cap bounds the cost; ~1.3 tokens a word
MAX_NEW = 64
ARMS = {  # name -> (model, tags in the prompt); todo 222's lineup is q35, q35n, then q4 or q4n, then q354* if needed
    "q35": ("Qwen/Qwen3.5-2B", False),
    "q35n": ("Qwen/Qwen3.5-2B", True),
    "q354": ("Qwen/Qwen3.5-4B", False),
    "q354n": ("Qwen/Qwen3.5-4B", True),
    "q2": ("Qwen/Qwen3-VL-2B-Instruct", False),
    "q2n": ("Qwen/Qwen3-VL-2B-Instruct", True),
    "q4": ("Qwen/Qwen3-VL-4B-Instruct", False),
    "q4n": ("Qwen/Qwen3-VL-4B-Instruct", True),
    "f2d": ("<DETAILED_CAPTION>", False),
    "f2m": ("<MORE_DETAILED_CAPTION>", False),  # the stage's task token (pad.caption.florence)
}
JUDGE = "Qwen/Qwen3-VL-8B-Instruct"
NOTHINK = {"enable_thinking": False}


# ---- prep (CPU)

def _range(name, a, b, hdr):
    """bytes [a, b) of v3's logical file NAME across its HF parts"""
    import requests
    out, parted = b"", _range.parted
    while a < b:
        pi, off = divmod(a, PART)
        n = min(b - a, PART - off)
        p = f"{name}.part{pi:03d}" if name in parted else name
        r = requests.get(f"https://huggingface.co/datasets/{REPO}/resolve/main/v3/{p}",
                         headers={**hdr, "Range": f"bytes={off}-{off + n - 1}"}, timeout=120)
        assert r.status_code == 206, (p, r.status_code)
        out, a = out + r.content, a + n
    return out


def prep(a):
    from concurrent.futures import ThreadPoolExecutor

    import torch
    from huggingface_hub import HfApi
    from huggingface_hub.utils import build_hf_headers
    from PIL import Image
    from scipy.special import expit

    from pad import nouns
    from pad.caption import CLEAR, MIN_PX
    from pad.gen.caption_match import CONTAINERS
    from pad.gen.one3 import render
    from pad.gen.siglip import Sig
    d, out = a.data, Path(a.out)
    (out / "img").mkdir(parents=True, exist_ok=True)
    z, tx = np.load(f"{d}/side.npz"), np.load(f"{d}/text2.npz")
    kind, ix = np.load(f"{d}/kind.npy"), np.load(f"{d}/index.npy", mmap_mode="r")
    ri = z["row_img"]
    H = np.flatnonzero(z["held2"] & ~(z["rej"][ri] >= 0.5))
    seg_img = np.repeat(np.arange(len(tx["off"]) - 1), np.diff(tx["off"]))
    desc = np.zeros(len(tx["off"]) - 1, bool)
    desc[seg_img[tx["part"] == 2]] = True  # v3_side.PARTS: title, view, desc, tags, author
    rng = np.random.default_rng(SEED)
    win = rng.choice(H[kind[H] == 1], N_WIN, replace=False)
    w = H[(kind[H] == 0) & ~desc[ri[H]]]
    w = w[np.unique(ri[w], return_index=True)[1]]  # one row an image
    rows = np.concatenate([win, rng.choice(w, N_WHOLE, replace=False)])
    print(f"{len(H)} held rows; {np.mean(kind[H] == 0):.3f} whole, of which {np.mean(~desc[ri[H[kind[H] == 0]]]):.3f}"
          " have no description", flush=True)
    hdr = build_hf_headers(token=os.environ.get("HF_TOKEN"))
    _range.parted = {f.path[3:].rsplit(".part", 1)[0] for f in HfApi(token=os.environ.get("HF_TOKEN"))
                     .list_repo_tree(REPO, "v3", repo_type="dataset") if ".part" in f.path}
    pal_off = 128  # pals.npy's header, (n, 64, 3) uint8
    with ThreadPoolExecutor(16) as ex:
        maps = list(ex.map(lambda r: _range("maps.bin", int(ix[r, 0]), int(ix[r, 0] + ix[r, 1]), hdr), rows))
        pals = list(ex.map(lambda r: _range("pals.npy", pal_off + r * 192, pal_off + (r + 1) * 192, hdr), rows))
    tower, h = Sig("cpu"), nouns.head()
    ok = np.array([str(v) not in CONTAINERS for v in h["vocab"]])
    meta = []
    for r, mb, pb in zip(rows, maps, pals):
        o, n, hh, ww = ix[r]
        m = np.frombuffer(zlib.decompress(mb), np.uint8).reshape(hh, ww)
        rgba = render(m, np.frombuffer(pb, np.uint8).reshape(64, 3).astype(np.int64), hh, ww)[1]
        rgb = rgba[..., :3] * (rgba[..., 3:] >= 128)  # emb_image's read: alpha dropped, clear pixels black
        x = tower.prep(torch.from_numpy(rgb).float() / 127.5 - 1)
        with torch.no_grad():  # the row's own vector, as Data.crop_vecs writes crop_sig
            v = torch.nn.functional.normalize(tower.m(pixel_values=x.to(tower.dt)).pooler_output.float(), dim=-1)
        P = expit(v.numpy()[0] @ h["W"] + h["b"]) * ok
        top = np.argsort(-P)[:12]  # Data.caption's window tags: at most 12, P >= CUT, likeliest first
        k = max(1, -(-MIN_PX // max(hh, ww)))
        Image.fromarray(rgb.repeat(k, 0).repeat(k, 1)).save(out / "img" / f"{r}.png")
        meta.append(dict(row=int(r), kind="window" if kind[r] else "whole", h=int(hh), w=int(ww),
                         clear=bool(np.mean(rgba[..., 3] < 128) > CLEAR),
                         tags=[str(h["vocab"][i]) for i in top if P[i] >= nouns.CUT]))
    json.dump(meta, open(out / "meta.json", "w"))
    t = [len(m["tags"]) for m in meta]
    print(f"{len(meta)} rows to {out}; tags a row {np.mean(t):.1f}, none on {np.mean(np.array(t) == 0):.3f}")


# ---- captioning (card)

# pad.caption.TRANSPARENT (§ 14ew), copied: the card side imports nothing from pad, whose caption module pulls in the
# store, and a bare Colab runtime has none of it
TRANSPARENT = "Its background is transparent (it may show as black), so do not describe a background colour."


def prompt(m, tags):
    bg = f"{TRANSPARENT} " if m["clear"] else ""
    # Every item in a list became a sentence of its own (3.5 sentences against "one or two", gate 2), so the
    # content is one sentence's parts. Style and mood are dropped: they were filler ("retro, limited palette"), and
    # the medium is known (§ 14ex frees the opening the same way).
    n = (f"In one sentence of at most {MAX_WORDS} words, say what it depicts as concretely as you can, what it is "
         "doing and where, with the main colours of each thing. Add the viewing angle only if it is obvious. Do not "
         "mention pixel art, the style or the mood.")
    if m["kind"] == "window":
        # "A window cut from ..." had Qwen3.5-2B caption a window frame on 10-20% of windows (gate 3)
        s = f"{bg}A region cropped from a larger pixel art scene, shown enlarged. {n}"
    else:
        s = f"{bg}Pixel art, shown enlarged. {n} If it is an object, a tile, an icon or a symbol, say so."
    s += " Describe only what is visible, in plain prose."
    if tags and m["tags"]:
        s += (f" A tagger that is usually right suggests: {', '.join(m['tags'])}. Mention those you can see and "
              "leave out any you cannot.")
    return s


class Util:
    """nvidia-smi's utilisation and memory, sampled each second while a timed section runs"""

    def __enter__(s):
        import subprocess
        s.u, s.go = [], True

        def run():
            while s.go:
                # nvidia-smi lists every card whatever CUDA_VISIBLE_DEVICES says, so name ours
                gpu = os.environ.get("CUDA_VISIBLE_DEVICES", "0").split(",")[0]
                q = subprocess.run(["nvidia-smi", "-i", gpu, "--query-gpu=utilization.gpu,memory.used",
                                    "--format=csv,noheader,nounits"], capture_output=True, text=True).stdout
                s.u.append([float(x) for x in q.split(",")[:2]])
                time.sleep(1)
        s.th, s.t0 = threading.Thread(target=run, daemon=True), time.time()
        s.th.start()
        return s

    def __exit__(s, *e):
        s.go, s.secs = False, time.time() - s.t0
        s.th.join()
        u = np.array(s.u or [[0, 0]])
        s.util, s.mem = float(u[:, 0].mean()), float(u[:, 1].max())


def florence(imgs, task, batch=16):
    """pad.caption.florence's read (the community checkpoint, fp16, greedy, batch 16 for a 15 GB card), without its
    store imports"""
    import torch
    from transformers import AutoProcessor, Florence2ForConditionalGeneration
    repo = "florence-community/Florence-2-large"
    if not hasattr(florence, "m"):
        florence.m = Florence2ForConditionalGeneration.from_pretrained(repo, dtype=torch.float16).cuda().eval()
        florence.p = AutoProcessor.from_pretrained(repo)
    m, proc = florence.m, florence.p
    for i in range(0, len(imgs), batch):
        chunk = imgs[i:i + batch]
        b = proc(text=[task] * len(chunk), images=chunk, return_tensors="pt", padding=True).to("cuda", torch.float16)
        with torch.inference_mode():
            out = m.generate(**b, max_new_tokens=200, num_beams=1, do_sample=False)
        for im, t in zip(chunk, proc.batch_decode(out, skip_special_tokens=False)):
            yield proc.post_process_generation(t, task=task, image_size=im.size)[task].replace("<pad>", "").strip()


def hf_chat(repo, imgs, prompts, batch=16):
    import torch
    from transformers import AutoModelForImageTextToText, AutoProcessor
    if getattr(hf_chat, "repo", None) != repo:
        hf_chat.m = AutoModelForImageTextToText.from_pretrained(repo, dtype=torch.float16, device_map="cuda").eval()
        hf_chat.p, hf_chat.repo = AutoProcessor.from_pretrained(repo), repo
        hf_chat.p.tokenizer.padding_side = "left"
    m, proc = hf_chat.m, hf_chat.p
    hf_chat.prep = hf_chat.gen = 0.0  # where the time goes: the processor on the host's CPUs, or the card
    for i in range(0, len(imgs), batch):
        t0 = time.time()
        msgs = [[{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": t}]}]
                for t in prompts[i:i + batch]]
        # Qwen3.5 thinks by default; a caption wants the answer only (Qwen3-VL's template ignores the flag)
        text = [proc.apply_chat_template(x, add_generation_prompt=True, tokenize=False, enable_thinking=False)
                for x in msgs]
        x = proc(text=text, images=imgs[i:i + batch], return_tensors="pt", padding=True).to("cuda")
        t1 = time.time()
        with torch.inference_mode():
            out = m.generate(**x, max_new_tokens=MAX_NEW, do_sample=False)
        caps = proc.batch_decode(out[:, x["input_ids"].shape[1]:], skip_special_tokens=True)  # syncs the card
        hf_chat.prep, hf_chat.gen = hf_chat.prep + t1 - t0, hf_chat.gen + time.time() - t1
        yield from (t.strip() for t in caps)


def caption(a):
    from PIL import Image
    d = Path(a.dir)
    meta = json.load(open(d / "meta.json"))[:a.first or None]
    model, tags = ARMS[a.arm]
    imgs = [Image.open(d / "img" / f"{m['row']}.png").convert("RGB") for m in meta]
    if a.px:  # redraw at the integer factor that reaches PX; NEAREST from k x to k2 x keeps each art pixel a block
        ks = [max(1, -(-a.px // max(m["h"], m["w"]))) for m in meta]
        imgs = [im.resize((m["w"] * k, m["h"] * k), Image.NEAREST) for im, m, k in zip(imgs, meta, ks)]
    arm = a.arm + (f"_px{a.px}" if a.px else "")
    if model.startswith("<"):
        list(florence(imgs[:16], model))  # load and warm outside the clock
        with Util() as u:
            caps = list(florence(imgs, model))
    elif a.engine == "hf":  # the fallback where vLLM will not run on the card; its rate is a lower bound
        caps = list(hf_chat(model, imgs[:8], [prompt(m, tags) for m in meta[:8]], a.batch))
        with Util() as u:
            caps = list(hf_chat(model, imgs, [prompt(m, tags) for m in meta], a.batch))
    else:
        import base64
        import io

        from vllm import LLM, SamplingParams

        def url(im):
            b = io.BytesIO()
            im.save(b, "PNG")
            return "data:image/png;base64," + base64.b64encode(b.getvalue()).decode()
        llm = LLM(model, dtype="half", max_model_len=2048, limit_mm_per_prompt={"image": 1}, seed=0,
                  gpu_memory_utilization=0.88, max_num_seqs=a.seqs)
        conv = [[{"role": "user", "content": [{"type": "image_url", "image_url": {"url": url(im)}},
                                              {"type": "text", "text": prompt(m, tags)}]}] for m, im in zip(meta, imgs)]
        sp = SamplingParams(temperature=0, max_tokens=MAX_NEW)
        llm.chat(conv[:8], sp, use_tqdm=False, chat_template_kwargs=NOTHINK)  # compile and warm outside the clock
        with Util() as u:
            caps = [o.outputs[0].text.strip() for o in llm.chat(conv, sp, use_tqdm=False, chat_template_kwargs=NOTHINK)]
    sfx = f"_first{a.first}" if a.first else ""
    json.dump({str(m["row"]): c for m, c in zip(meta, caps)}, open(d / f"cap_{arm}{sfx}.json", "w"), indent=0)
    words = [len(c.split()) for c in caps]
    cut = np.mean([not c.rstrip().endswith((".", "!", "?", '"')) for c in caps])  # stopped by MAX_NEW mid-sentence
    r = dict(n=len(caps), secs=round(u.secs, 1), img_min=round(60 * len(caps) / u.secs, 1), util=round(u.util),
             mem_mb=round(u.mem), words=round(float(np.mean(words)), 1), words_p90=int(np.percentile(words, 90)),
             cut=round(float(cut), 3), px=imgs[0].size[0])
    if a.engine == "hf" and not model.startswith("<"):
        r["prep_share"] = round(hf_chat.prep / (hf_chat.prep + hf_chat.gen), 3)
    elif a.engine == "vllm" and not model.startswith("<"):
        r["seqs"] = a.seqs
    rf = d / f"rates{sfx}.json"
    rates = json.load(open(rf)) if rf.exists() else {}
    rates[arm] = r
    json.dump(rates, open(rf, "w"), indent=1)
    print(arm, r)
    for m, c in list(zip(meta, caps))[:4]:
        print(f"  {m['kind']} {m['row']} tags={m['tags'][:6]}\n    {c}")


# ---- invented nouns

def claims(a):
    sys.path.insert(0, str(Path(__file__).parent.parent))
    from content_ridge import BG, RX  # the chip deck's own cleaning, as content_chips.nouns
    import spacy
    d = Path(a.dir)
    nlp = spacy.load("en_core_web_sm", disable=["parser", "ner"])
    stop = _not_content()
    out = {}
    for f in sorted(d.glob("cap_*.json")):
        if "_first" in f.name:
            continue
        caps = json.load(open(f))
        rows = list(caps)
        docs = nlp.pipe((RX.sub(" ", BG.sub(" ", caps[r])) for r in rows), batch_size=256)
        out[f.stem[4:]] = {r: sorted({w.lemma_.lower() for w in doc if w.pos_ == "NOUN" and w.lemma_.isalpha()
                                      and w.lemma_.lower() not in stop}) for r, doc in zip(rows, docs)}
    json.dump(out, open(d / "claims.json", "w"))
    n = {(r, w) for arm in out.values() for r, ws in arm.items() for w in ws}
    print({k: round(np.mean([len(v) for v in arm.values()]), 2) for k, arm in out.items()}, len(n), "distinct claims")


def _not_content():
    """content_chips.NOT_CONTENT, read without importing it (it imports the store)"""
    import ast
    src = (Path(__file__).parent.parent / "content_chips.py").read_text()
    node = next(n for n in ast.parse(src).body if isinstance(n, ast.Assign)
                and getattr(n.targets[0], "id", "") == "NOT_CONTENT")
    # set("""...""".split()) | set(...): string literals and set() only, so nothing else is in scope
    return eval(compile(ast.Expression(node.value), "content_chips", "eval"), {"__builtins__": {}, "set": set})


def judge(a):
    """P(yes) of yes+no off the first answer token, § 14fr's question, one (image, noun) a prompt"""
    import torch
    from PIL import Image
    from transformers import AutoModelForImageTextToText, AutoProcessor, BitsAndBytesConfig
    d = Path(a.dir)
    cl = json.load(open(d / "claims.json"))
    pairs = sorted({(r, w) for arm in cl.values() for r, ws in arm.items() for w in ws})
    jf = d / "judged.json"
    done = json.load(open(jf)) if jf.exists() else {}
    pairs = [p for p in pairs if f"{p[0]}|{p[1]}" not in done]
    proc = AutoProcessor.from_pretrained(JUDGE)
    proc.tokenizer.padding_side = "left"
    m = AutoModelForImageTextToText.from_pretrained(
        JUDGE, device_map="cuda", quantization_config=BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.float16)).eval()
    tok = proc.tokenizer
    yes = [tok.encode(w, add_special_tokens=False)[0] for w in ("yes", "Yes")]
    no = [tok.encode(w, add_special_tokens=False)[0] for w in ("no", "No")]
    q = "Does it contain {}? Answer yes or no."
    with Util() as u:
        for i in range(0, len(pairs), a.batch):
            b = pairs[i:i + a.batch]
            msgs = [[{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": q.format(w)}]}]
                    for _, w in b]
            text = [proc.apply_chat_template(x, add_generation_prompt=True, tokenize=False) for x in msgs]
            ims = [Image.open(d / "img" / f"{r}.png").convert("RGB") for r, _ in b]
            x = proc(text=text, images=ims, return_tensors="pt", padding=True).to("cuda")
            with torch.inference_mode():
                lp = m(**x).logits[:, -1].float().softmax(-1)
            py = (lp[:, yes].sum(1) / (lp[:, yes].sum(1) + lp[:, no].sum(1))).tolist()
            done.update({f"{r}|{w}": p for (r, w), p in zip(b, py)})
            if i // a.batch % 20 == 0:
                json.dump(done, open(jf, "w"))
                print(f"{i + len(b)}/{len(pairs)}", flush=True)
    json.dump(done, open(jf, "w"))
    print(f"judged {len(pairs)} in {u.secs:.0f}s, card {u.util:.0f}%")


# ---- score (CPU)

def boot(x, n=2000):
    x = np.asarray(x, float)
    s = np.random.default_rng(0).choice(len(x), (n, len(x))).astype(int)
    return x.mean(), *np.percentile(x[s].mean(1), [2.5, 97.5])


def score(a):
    import torch
    from PIL import Image
    from transformers import CLIPModel, CLIPProcessor
    d = Path(a.dir)
    meta = json.load(open(d / "meta.json"))
    rows = [str(m["row"]) for m in meta]
    arms = [f.stem[4:] for f in sorted(d.glob("cap_*.json")) if "_first" not in f.name]
    caps = {k: json.load(open(d / f"cap_{k}.json")) for k in arms}
    rates = json.load(open(d / "rates.json"))
    cl = json.load(open(d / "claims.json")) if (d / "claims.json").exists() else {}
    jd = json.load(open(d / "judged.json")) if (d / "judged.json").exists() else {}
    clip = CLIPModel.from_pretrained("openai/clip-vit-base-patch32").eval()
    proc = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")
    def emb(o):  # transformers 5 returns the output object, its pooler_output projected; 4 returned the tensor
        return o if isinstance(o, torch.Tensor) else o.pooler_output
    with torch.no_grad():
        iv = torch.cat([emb(clip.get_image_features(**proc(images=[Image.open(d / "img" / f"{r}.png").convert("RGB")
                                                                     for r in rows[i:i + 64]], return_tensors="pt")))
                        for i in range(0, len(rows), 64)])
        iv = torch.nn.functional.normalize(iv, dim=-1)
        tv = {k: torch.nn.functional.normalize(torch.cat([emb(clip.get_text_features(**proc(
            text=[caps[k][r] for r in rows[i:i + 64]], return_tensors="pt", padding=True, truncation=True,
            max_length=77))) for i in range(0, len(rows), 64)]), dim=-1) for k in arms}
    kinds = np.array([m["kind"] for m in meta])
    hit = {}
    for k in arms:
        h = np.zeros(len(rows))
        for kd in ("window", "whole"):
            j = np.flatnonzero(kinds == kd)
            s = tv[k][j] @ iv[j].T
            h[j] = (s.argmax(1) == torch.arange(len(j))).float().numpy()
        hit[k] = h
    best = max(arms, key=lambda k: hit[k].mean())
    res = {}
    print(f"best on R@1: {best}\n")
    print("| arm | R@1 window (500) | R@1 whole (200) | minus best [95%] | invented a caption | "
          "captions with one | nouns | words | img/min (card %) |")
    print("|---|---|---|---|---|---|---|---|---|")
    for k in arms:
        w, wh = boot(hit[k][kinds == "window"]), boot(hit[k][kinds == "whole"])
        dlt = boot(hit[k] - hit[best])
        inv = [sum(jd.get(f"{r}|{n}", 1) < 0.5 for n in cl.get(k, {}).get(r, [])) for r in rows]
        nn = np.mean([len(cl.get(k, {}).get(r, [])) for r in rows])
        iv_, one = boot(inv), boot(np.array(inv) > 0)
        rt = rates.get(k, {})
        res[k] = dict(r1_window=w, r1_whole=wh, minus_best=dlt, invented=iv_, with_one=one, nouns=nn, **rt)
        f = lambda t: f"{t[0]:.3f} [{t[1]:.3f}, {t[2]:.3f}]"
        print(f"| {k} | {f(w)} | {f(wh)} | {f(dlt)} | {f(iv_)} | {f(one)} | {nn:.1f} | {rt.get('words', '')} | "
              f"{rt.get('img_min', '')} ({rt.get('util', '')}%) |")
    for k in arms:  # does a primed arm repeat the head's wrong tags?
        if not ARMS[k.split("_px")[0]][1] or not jd:
            continue
        said = [(r, t) for m in meta for r in [str(m["row"])] for t in m["tags"] if t in cl[k].get(r, [])]
        bad = [jd[f"{r}|{t}"] < 0.5 for r, t in said if f"{r}|{t}" in jd]
        tot = sum(len(m["tags"]) for m in meta)
        print(f"{k}: names {len(said)} of {tot} offered tags ({len(said) / max(tot, 1):.3f}); "
              f"the judge calls {np.mean(bad):.3f} of those absent")
    json.dump(res, open(d / "score.json", "w"), indent=1, default=float)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("cmd", choices=["prep", "caption", "claims", "judge", "score"])
    p.add_argument("--data")
    p.add_argument("--out")
    p.add_argument("--dir")
    p.add_argument("--arm", choices=list(ARMS))
    p.add_argument("--first", type=int, default=0)
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--engine", choices=["vllm", "hf"], default="vllm")
    # vLLM's cap on sequences in flight; 64 fills a T4-sized card, a larger card's KV cache holds more
    p.add_argument("--seqs", type=int, default=64)
    p.add_argument("--px", type=int, default=0, help="redraw to this long side (0: as prep saved it, MIN_PX)")
    a = p.parse_args()
    globals()[a.cmd](a)
