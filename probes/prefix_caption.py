"""todo/139 option 2's gate: a prefix captioner on the stored SigLIP2 vector
(ClipCap's shape), 50k pairs, an hour of card. A small mapper turns the 1152-d
vector into K soft tokens of a small LM with a LoRA; the pixel facts and
`nouns.text` (the subject head's noun + the z-ranked nouns) ride beside it as
plain text, and the LM writes the teacher's caption.

§ 14iw said the vector holds relation words beyond the caption's nouns, per
word and by a logistic. This asks the question a decoder has to answer: does
it get them out in a sentence? So there are two arms on identical rows:

* **prefix** - soft tokens from the vector + the facts and nouns as text.
* **text** - the facts and nouns only. A fluent LM around the noun list, and
  the control: whatever prefix does not beat it on is prose, not the vector.

Read on three things, none of which trains on its own rows (the corpus
subjects, the chip deck's images and every family of either are out of the
fit; a fifth of the remaining *families* are held out):

* `bench.judged` on `--set corpus` - the subject, against the noun text the
  store already gives for a matmul (0.696, § 14hu) and against the text arm.
* relation words on 2,000 held-out rows: micro-F1 of the generated caption's
  verbs / prepositions / count words against the teacher's own, with nouns as
  the scale, the nearest train neighbour's caption (the floor the entry
  names: a decoder can always learn to copy it) and the *next* row's teacher
  caption (what every caption shares: "against a dark background"). **The
  label is the captioner's word** - nobody has graded a relation.
* the chip deck: a (present, absent) pair ordered by "the caption names it".

Both heads in `nouns.text` were fitted on `merged` rows that may sit in the
held-out fifth, which makes the *text* arm's nouns better there than on a new
row - it leans against prefix, not for it.

    ./gpu-job.sh prefix-cap env -u PYTHONPATH PYTHONPATH=. .venv/bin/python probes/prefix_caption.py all
    ... prefix_caption.py train merged prefix     # one arm; resumes from last.pt
    ... prefix_caption.py score                   # the judge wants the card too

`--full` is step 6: the prefix arm on every live `qwen3-vl` caption, one
epoch, into its own directory, scored beside the 50k run's texts:

    ./gpu-job.sh prefix-cap-full env -u PYTHONPATH PYTHONPATH=. .venv/bin/python probes/prefix_caption.py full --full

todo/145, the patch arm: SigLIP2's 9x9-pooled patch grid as 81 more soft
tokens behind the pooled prefix, on the same 50k rows, scored beside them and
against the 4B:

    ./gpu-job.sh patch-cap env -u PYTHONPATH PYTHONPATH=. .venv/bin/python probes/prefix_caption.py patch

The owner's whole-caption cards (step 7), dealt from the full run's texts and
read back:

    env -u PYTHONPATH PYTHONPATH=. .venv/bin/python probes/prefix_caption.py deck --full
    env -u PYTHONPATH PYTHONPATH=. .venv/bin/python probes/prefix_caption.py picks
"""
import json
import sys
import time
from pathlib import Path

import numpy as np

FULL = "--full" in sys.argv
GATE = Path("scratchpad/prefix_caption")
OUT = GATE.with_name("prefix_caption_full") if FULL else GATE
LM = "Qwen/Qwen3-0.6B"
N, HELD = (10**7 if FULL else 50_000), 2_000
K = 8               # soft tokens; ClipCap's MLP mapper used 10 on a 512-d CLIP
G = 9               # the patch arm's grid side (todo/145, `tokens`)
# 16, not 32: the logits and their gradient are ~14 bytes x 151,669 words a caption
# token, and 32 captions of ~70 tokens were 9.3 GB of a 12 GB card before the LM's own
# one epoch on the full set is 18x the gate's two, ~2.7 h at its 0.17 s/step
EPOCHS, BATCH, LR = (1 if FULL else 2), 16, 2e-4
MAXTOK = 128        # merged's longest caption in 2,000 is 92 words
# the house clock (CLAUDE.md): a save every 30 min of train time, whatever a step costs
EVAL_S = 30 * 60
COS = 0.98          # a neighbour above it is an unproved copy (vector_text.py)
SMOKE = "--smoke" in sys.argv
RELATION = {"VERB": "verb", "ADP": "preposition", "NUM": "count", "NOUN": "noun"}


def f1(G, T):
    """Per row (hits, written, wanted) for two lists of sets; micro-F1 of any
    resample is 2 * hits / (written + wanted) over its rows."""
    return np.array([(len(g & t), len(g), len(t)) for g, t in zip(G, T)], float)


def micro(c):
    return 2 * c[:, 0].sum() / max(c[:, 1:].sum(), 1)


def data(teacher):
    """The rows both arms train on, cut once and kept: `captions` grows under a
    running pipeline, so the same md5-ordered LIMIT an hour later is other rows."""
    f = OUT / f"{teacher}-data.npz"
    if f.exists():
        return dict(np.load(f))
    sys.path.insert(0, str(Path(__file__).parent))
    import content_chips as cc
    import relation_words as rw

    from pad import bench, nouns, pg
    from pad import db as dbmod
    db = dbmod.connect()
    ev = list(bench.evalset(db, 1000, source="corpus")[0])
    chips = sorted({r[0] for r in cc.judged(db)})
    fams = {g for _, g in db.execute(
        f"SELECT f.image_id, f.id FROM ({pg._FAMILY}) f WHERE f.image_id = ANY(?)", (ev + chips,))}
    # 0.8 of 75k is 60k train rows before the eval families leave
    rows, X, held = rw.load(teacher, N if FULL else 75_000)
    keep = np.array([r[0] not in set(ev + chips) and r[2] not in fams for r in rows])
    split = {"train": np.flatnonzero(keep & ~held)[:N], "held": np.flatnonzero(keep & held)[:HELD]}
    if FULL:
        # only the 2,000 rows' own families leave the fit, not the whole held fifth
        fam = np.array([r[2] if r[2] is not None else -r[0] for r in rows])
        split["train"] = np.flatnonzero(keep & ~np.isin(fam, fam[split["held"]]))
    D = {}
    for s, j in split.items():
        D[f"ids_{s}"], D[f"X_{s}"] = np.array([rows[i][0] for i in j]), X[j]
        D[f"text_{s}"] = np.array([" ".join(rows[i][1].split()) for i in j])
        D[f"fam_{s}"] = np.array([rows[i][2] if rows[i][2] is not None else -rows[i][0] for i in j])
    for s, ids in (("corpus", ev), ("chips", chips)):
        Xs, ok = rw.load_vectors(db, ids)
        D[f"ids_{s}"], D[f"X_{s}"] = np.array(ids)[ok], Xs[ok]
    for s in ("train", "held", "corpus", "chips"):
        ids = D[f"ids_{s}"].tolist()
        # native_*: the grid the picture was drawn on, where `clean` found one
        fact = {r[0]: f"{r[1]}x{r[2]} px" + (f", {r[3]} colours" if r[3] else "")
                + (f", {r[4]} frames" if (r[4] or 1) > 1 else "") for r in db.execute(
            "SELECT id, COALESCE(native_w, width), COALESCE(native_h, height), n_colors, n_frames"
            " FROM images WHERE id = ANY(?)", (ids,))}
        # chunked: argsort over the whole vocab for 900k rows at once is ~50 GB
        D[f"nouns_{s}"] = np.array([t for a in range(0, len(ids), 50_000)
                                    for t in nouns.text(D[f"X_{s}"][a:a + 50_000])])
        D[f"prompt_{s}"] = np.array([f"{fact[i]}\nnouns: {n}\ncaption:"
                                     for i, n in zip(ids, D[f"nouns_{s}"])])
        print(f"  {teacher} {s}: {len(ids):,} rows, e.g. {D[f'prompt_{s}'][0]!r}", flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    np.savez(f, **D)
    return D


def pool_grid(h):
    """(B, g*g, C) row-major patch tokens -> (B, G*G, C), each cell the mean of
    its (g/G)^2 patches, still row-major."""
    import torch
    B, n, C = h.shape
    g = int(n ** 0.5)
    h = torch.nn.functional.avg_pool2d(h.view(B, g, g, C).permute(0, 3, 1, 2), g // G)
    return h.permute(0, 2, 3, 1).reshape(B, G * G, C)


def tokens(teacher):
    """todo/145: SigLIP2's patch grid for every row of data(), 3x3-pooled to
    G x G and kept as fp16 beside it. The pooled vector is one 1152-d point and
    cannot hold facing, counts or lettering (§ 14ff, § 14iz); the grid is
    27x27 at patch 14, so 9x9 is an exact pool and 81 soft tokens.

    The same forward's pooled output is read against the stored vector, which
    says the image and its preprocessing are the ones `emb_image` was written
    from."""
    import torch

    from pad import embed
    from pad import db as dbmod
    D = data(teacher)
    model, _ = embed._load("siglip2")
    db = dbmod.connect()
    for s in ("corpus", "chips", "held", "train"):
        f = OUT / f"{teacher}-tokens-{s}.npy"
        if f.exists():
            continue
        ids = D[f"ids_{s}"].tolist()
        path = dict(db.execute("SELECT id, COALESCE(clean_path, path) FROM images WHERE id = ANY(?)",
                               (ids,)))
        db.commit()
        at = {p: j for j, p in enumerate(path[i] for i in ids)}
        T = np.lib.format.open_memmap(f.with_suffix(".part.npy"), "w+", np.float16,
                                      (len(ids), G * G, 1152))
        ok, cos, t0 = np.zeros(len(ids), bool), [], time.time()
        paths = [path[i] for i in ids]
        chunks = (paths[a:a + 32] for a in range(0, len(paths), 32))
        with torch.inference_mode():
            for chunk, px in embed._prepped(chunks, embed.IMAGE_MODEL):
                if px is None:
                    continue
                o = model.vision_model(pixel_values=torch.from_numpy(embed._take(px)).to(
                    embed.DEVICE, model.dtype))
                j = np.array([at[p] for p in chunk])
                T[j] = pool_grid(o.last_hidden_state).cpu().numpy()
                ok[j] = True
                v = embed._norm(o.pooler_output)
                cos += (v * D[f"X_{s}"][j]).sum(1).tolist()
                if ok.sum() % 3200 < len(j):
                    print(f"  tokens {s} {ok.sum():,}/{len(ids):,} {time.time() - t0:.0f}s,"
                          f" cos to stored p1 {np.percentile(cos, 1):.4f}", flush=True)
        T.flush()
        del T
        np.save(f.with_name(f"{teacher}-tokens-{s}-ok.npy"), ok)
        f.with_suffix(".part.npy").rename(f)
        print(f"tokens {s}: {ok.sum():,} of {len(ids):,} decoded in {time.time() - t0:.0f}s;"
              f" pooled cos to stored p1 {np.percentile(cos, 1):.4f} p50 {np.median(cos):.4f}",
              flush=True)


def train(teacher, arm):
    import torch
    from peft import LoraConfig, get_peft_model, get_peft_model_state_dict, set_peft_model_state_dict
    from transformers import AutoModelForCausalLM, AutoTokenizer, get_cosine_schedule_with_warmup

    from pad import bench, util
    torch.manual_seed(139)
    torch.set_float32_matmul_precision("high")
    D, dev = data(teacher), util.device()
    out = OUT / f"{teacher}-{arm}"
    out.mkdir(parents=True, exist_ok=True)
    tok = AutoTokenizer.from_pretrained(LM)
    lm = get_peft_model(AutoModelForCausalLM.from_pretrained(LM), LoraConfig(
        r=16, lora_alpha=32, target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
        task_type="CAUSAL_LM")).to(dev)
    emb = lm.get_input_embeddings()
    core = lm.get_base_model()
    d, k = emb.embedding_dim, {"prefix": K, "text": 0, "patch": K + G * G}[arm]
    mapper = torch.nn.Sequential(torch.nn.Linear(1152, 2048), torch.nn.GELU(),
                                 torch.nn.Linear(2048, K * d)).to(dev)
    # the patch arm keeps the pooled prefix and adds the grid behind it, one
    # token a cell: the question is what the grid holds that the vector does not
    proj = torch.nn.Sequential(torch.nn.LayerNorm(1152), torch.nn.Linear(1152, 2048), torch.nn.GELU(),
                               torch.nn.Linear(2048, d)).to(dev)
    Tk = {s: np.load(OUT / f"{teacher}-tokens-{s}.npy", mmap_mode="r" if s == "train" else None)
          for s in ("train", "held", "corpus", "chips")} if arm == "patch" else {}
    # stored vectors are unit-norm, ~0.03 a coordinate
    mu, sd = D["X_train"].mean(0), D["X_train"].std(0) + 1e-6
    P = {s: tok(D[f"prompt_{s}"].tolist())["input_ids"] for s in ("train", "held", "corpus", "chips")}
    C = {s: [t[:MAXTOK] + [tok.eos_token_id] for t in
             tok([" " + t for t in D[f"text_{s}"].tolist()])["input_ids"]] for s in ("train", "held")}
    cast = torch.autocast(dev, torch.bfloat16, enabled=dev == "cuda")

    def soft(s, idx):
        x = torch.from_numpy((D[f"X_{s}"][idx] - mu) / sd).to(dev)
        if arm != "patch":
            return mapper(x).view(len(idx), K, d)[:, :k]
        t = torch.from_numpy(np.asarray(Tk[s][idx])).to(dev)
        return torch.cat([mapper(x).view(len(idx), K, d), proj(t.float())], 1)

    def loss(s, idx):
        seqs = [P[s][i] + C[s][i] for i in idx]
        T = max(map(len, seqs))
        ids = torch.full((len(idx), T), tok.pad_token_id)
        lab = torch.full((len(idx), k + T), -100)
        att = torch.zeros((len(idx), k + T), dtype=torch.long)
        for r, (i, q) in enumerate(zip(idx, seqs)):
            ids[r, :len(q)] = torch.tensor(q)
            lab[r, k + len(P[s][i]):k + len(q)] = torch.tensor(C[s][i])
            att[r, :k + len(q)] = 1
        lab = lab.to(dev)[:, 1:]
        with cast:
            e = torch.cat([soft(s, idx), emb(ids.to(dev))], 1)
            h = core.model(inputs_embeds=e, attention_mask=att.to(dev)).last_hidden_state[:, :-1]
            # the head on caption positions only: `labels=` builds fp32 logits for
            # prompt position too, 3.3 GB at batch 32
            return torch.nn.functional.cross_entropy(core.lm_head(h[lab >= 0]).float(), lab[lab >= 0])

    def held_loss(n=512):
        lm.eval()
        with torch.no_grad():
            v = float(np.mean([loss("held", np.arange(a, a + 64)).item() for a in range(0, n, 64)]))
        lm.train()
        return v

    n = 256 if SMOKE else len(P["train"])
    per = n // BATCH
    steps = EPOCHS * per
    opt = torch.optim.AdamW([p for m in (lm, mapper, proj) for p in m.parameters() if p.requires_grad],
                            lr=LR, weight_decay=0.01)
    sched = get_cosine_schedule_with_warmup(opt, min(100, steps // 10), steps)
    step, best = 0, float("inf")
    if (out / "last.pt").exists():
        ck = torch.load(out / "last.pt", map_location=dev)
        mapper.load_state_dict(ck["mapper"])
        proj.load_state_dict(ck["proj"])
        set_peft_model_state_dict(lm, ck["lora"])
        opt.load_state_dict(ck["opt"])
        sched.load_state_dict(ck["sched"])
        step, best = ck["step"], ck["best"]
        print(f"{teacher}-{arm}: resumed at step {step}/{steps}", flush=True)

    def save():
        nonlocal best
        v = held_loss()
        new, best = v < best, min(v, best)
        ck = {"mapper": mapper.state_dict(), "proj": proj.state_dict(), "lora": get_peft_model_state_dict(lm),
              "opt": opt.state_dict(), "sched": sched.state_dict(), "step": step, "best": best}
        torch.save(ck, out / "last.pt")
        if new:
            torch.save(ck, out / "best.pt")
        print(f"  step {step}/{steps}: held loss {v:.4f}{' (best)' if new else ''}", flush=True)
        return v

    lm.train()
    t0 = t_eval = time.time()
    tot, start, v = 0.0, step, None
    with bench.card() as smi:
        while step < steps:
            e, b = divmod(step, per)
            if not b or step == start:
                perm = np.random.default_rng(139 + e).permutation(n)
            out_ = loss("train", perm[b * BATCH:(b + 1) * BATCH])
            out_.backward()
            torch.nn.utils.clip_grad_norm_(opt.param_groups[0]["params"], 1.0)
            opt.step()
            sched.step()
            opt.zero_grad(set_to_none=True)
            step += 1
            tot += out_.item()
            if step % 100 == 0:
                print(f"  {teacher}-{arm} step {step}/{steps}: loss {tot / 100:.4f},"
                      f" {(time.time() - t0) / (step - start):.3f} s/step", flush=True)
                tot = 0.0
            if time.time() - t_eval >= EVAL_S or step == steps:
                v = save()
                t_eval = time.time()
    if step > start:
        print(f"{teacher}-{arm}: {step - start} steps, " + bench.rate(smi, (step - start) * BATCH), flush=True)

    lm.eval()
    texts, n_gen = {}, 0
    with bench.card() as smi, torch.no_grad(), cast:
        pad = emb(torch.tensor([tok.pad_token_id], device=dev))
        for s in ("corpus", "held", "chips"):
            ids, got = D[f"ids_{s}"][:64 if SMOKE else None], []
            for a in range(0, len(ids), 96):
                idx = np.arange(a, min(a + 96, len(ids)))
                T, pre = max(len(P[s][i]) for i in idx), soft(s, idx)
                # left-padded so the prefix sits against the prompt, as it trained
                e = torch.stack([torch.cat([pad.expand(T - len(P[s][i]), -1).to(pre.dtype), pre[r],
                                            emb(torch.tensor(P[s][i], device=dev)).to(pre.dtype)])
                                 for r, i in enumerate(idx)])
                att = torch.tensor([[0] * (T - len(P[s][i])) + [1] * (k + len(P[s][i])) for i in idx],
                                   device=dev)
                o = lm.generate(inputs_embeds=e, attention_mask=att, max_new_tokens=MAXTOK,
                                do_sample=False, eos_token_id=tok.eos_token_id,
                                pad_token_id=tok.pad_token_id)
                got += [" ".join(t.split()) for t in tok.batch_decode(o, skip_special_tokens=True)]
                print(f"  {teacher}-{arm} wrote {s} {len(got)}/{len(ids)}", flush=True)
            texts[s] = dict(zip(map(str, ids.tolist()), got))
            n_gen += len(got)
    line = bench.rate(smi, n_gen, corpus=5_764_023)
    print(f"{teacher}-{arm} generation: {line}", flush=True)
    for i, t in list(texts["corpus"].items())[:5]:
        print(f"    {i}: {t}", flush=True)
    (out / "texts.json").write_text(json.dumps(
        {**texts, "held_loss": v if v is not None else best, "rate": line}))


def relations(name, runs):
    """Micro-F1 of written relation words against the teacher's, held-out rows."""
    sys.path.insert(0, str(Path(__file__).parent))
    import relation_words as rw
    D = data(name)
    ids, T = [str(i) for i in D["ids_held"].tolist()], D["text_held"].tolist()
    # the floor the entry names: the nearest train row of another family
    S = D["X_held"] @ D["X_train"].T
    S[D["fam_held"][:, None] == D["fam_train"][None]] = -1
    S[S >= COS] = -1
    arms = {"knn": D["text_train"][S.argmax(1)].tolist(), "nouns": D["nouns_held"].tolist()}
    got = {k[len(name) + 1:]: r["held"] for k, r in runs.items() if k.startswith(name + "-")}
    # the 50k run's held rows are mostly the same md5 prefix; compare on the shared ones
    j = [k for k, i in enumerate(ids) if all(i in g for g in got.values())]
    ids, T = [ids[k] for k in j], [T[k] for k in j]
    arms = {a: [v[k] for k in j] for a, v in arms.items()}
    arms.update({a: [g[i] for i in ids] for a, g in got.items()})
    base = "text" if "text" in arms else "prefix50k"
    sets = {a: rw.parse(t) for a, t in {"teacher": T, **arms}.items()}
    # the probe's own seed: these intervals are cited
    rng = np.random.default_rng(139)
    J = rng.integers(0, len(T), (1000, len(T)))
    print(f"\n{name}: micro-F1 of written words against the teacher's caption, {len(T):,} held-out rows"
          f" (a teacher caption has {np.mean([len(s) for s in T and sets['teacher']]):.1f})")
    print("class        " + "".join(f"{a:>10}" for a in arms) + f"   next row   prefix - {base} [95%]")
    for c, label in RELATION.items():
        cut = {a: [{w for w in s if w[0] == c} for s in v] for a, v in sets.items()}
        cnt = {a: f1(cut[a], cut["teacher"]) for a in arms}
        line = f"{label:12} " + "".join(f"{micro(cnt[a]):10.3f}" for a in arms)
        if "prefix" in arms:
            nxt = cut["teacher"][1:] + cut["teacher"][:1]
            bs = np.array([micro(cnt["prefix"][j]) - micro(cnt[base][j]) for j in J])
            lo, hi = np.percentile(bs, [2.5, 97.5])
            line += (f"   {micro(f1(cut['prefix'], nxt)):8.3f}   "
                     f"{micro(cnt['prefix']) - micro(cnt[base]):+.3f} [{lo:+.3f}, {hi:+.3f}]")
        print(line, flush=True)


def score():
    sys.path.insert(0, str(Path(__file__).parent))
    import content_chips as cc

    from pad import bench
    from pad import db as dbmod
    db = dbmod.connect()
    runs = {p.parent.name: json.loads(p.read_text()) for p in sorted(OUT.glob("*/texts.json"))}
    if FULL:
        runs["qwen3-vl-prefix50k"] = json.loads((GATE / "qwen3-vl-prefix" / "texts.json").read_text())
    for name, r in runs.items():
        print(f"{name}: held loss {r['held_loss']:.4f}; {r['rate']}")
    teachers = sorted({n.rsplit("-", 1)[0] for n in runs})
    for t in teachers:
        relations(t, runs)

    rows = cc.judged(db)
    top, wide = cc.load_vocab(), cc.load_vocab(wide=True)
    known = {k: set(wide[:k]) for k in (len(top), len(wide))}
    rows = [r for r in rows if r[1] in known[r[3].get("vocab", len(top))]]
    cards = {i: c for i, _, _, c in rows}
    scorers = {"merged (stored)": lambda n, c: float(n in c["cap"].get("merged", ()))}
    for name, r in runs.items():
        for i, s in zip(r["chips"], cc.nouns(list(r["chips"].values()))):
            if int(i) in cards:
                cards[int(i)].setdefault("gen", {})[name] = s
        scorers[name] = lambda n, c, name=name: float(n in c.get("gen", {}).get(name, ()))
    print(f"\nchip deck, {len(rows)} chips on {len(cards)} images: same-noun (present, absent)"
          " pairs ordered right by 'the caption names it'")
    for name, sc in scorers.items():
        v, k, lo, hi, _ = cc.pairs(rows, sc)
        print(f"  {name:18} {v:.3f} [{lo:.3f}, {hi:.3f}] over {k:,} pairs", flush=True)

    ids, _, truth, _, _ = bench.evalset(db, 1000, source="corpus")
    cands = {name: [r["corpus"].get(str(i), "") for i in ids] for name, r in runs.items()}
    D = data(teachers[0])
    noun = dict(zip(D["ids_corpus"].tolist(), D["nouns_corpus"].tolist()))
    cands["nouns"] = [noun.get(i, "") for i in ids]
    for m in ("merged", "qwen3-vl"):
        got = dict(db.execute("SELECT image_id, text FROM captions WHERE model = ?"
                              " AND image_id = ANY(?)", (m, list(ids))))
        cands[m] = [got.get(i, "") for i in ids]
    # the 4B serves qwen3-vl since 2026-10-16 (§ 14ja), so todo/145's gate is against it
    four = Path("scratchpad/cheap_teacher/4b-q8.json")
    if four.exists():
        got = json.loads(four.read_text())["texts"]
        cands["qwen3-vl-4b"] = [got.get(str(i), "") for i in ids]
    with bench.card() as smi:
        # every table after the first is its answers again, from the cache; against
        # qwen3-vl is the student against its own teacher
        for ref in [r for r in ["nouns", "qwen3-vl", "qwen3-vl-4b", "qwen3-vl-prefix", "qwen3-vl-prefix50k"] + [f"{t}-text" for t in teachers]
                    if r in cands]:
            print(f"\njudged subject on --set corpus, against {ref}\n{bench.JUDGED_HEAD}")
            for r in bench.judged(cands, truth, ref=ref, seed=139):
                print(bench.judged_line(r), flush=True)
    print(bench.judge_rate(smi))


def deck():
    """todo/139 step 7: the owner's whole-caption cards, the full student's
    paragraph against stored qwen3-vl on the corpus ruler's rows (held out of
    training). Scene rows only, as merge_ablate's deck, because the scene
    backlog is what the student would write; sides dealt blind."""
    import random

    from pad import bench, pg
    from pad import db as dbmod
    db = dbmod.connect()
    ids, _, _, _, _ = bench.evalset(db, 1000, source="corpus")
    gen = json.loads((OUT / "qwen3-vl-prefix" / "texts.json").read_text())["corpus"]
    ref = dict(db.execute("SELECT image_id, text FROM captions WHERE model = 'qwen3-vl'"
                          " AND image_id = ANY(?)", (list(ids),)))
    scene = dict(db.execute(
        "SELECT i.id, f.conf FROM images i JOIN image_facts f ON f.image_id = i.id"
        f" AND f.attr = 'bg:scene' AND f.source = 'head' WHERE i.id = ANY(?) AND {pg.LIVE}"
        f" AND {pg.gate_sql()} AND f.conf >= 0.5", (list(ids),)))
    rng, cards = random.Random(139), []
    for i in ids:
        if i not in scene or not ref.get(i) or not gen.get(str(i)):
            continue
        a, b = "stored qwen3-vl", "prefix student"
        t = {a: ref[i], b: gen[str(i)]}
        a, b = (a, b) if rng.random() < 0.5 else (b, a)
        cards.append({"id": i, "note": f"P(scene) {scene[i]:.2f}",
                      "rows": [{"model": "student", "a": t[a], "b": t[b], "a_is": a, "b_is": b}]})
    print(f"{len(scene)} gated scene rows of {len(ids)}, dealing {len(cards)}")
    path = dbmod.STORE / "student_ab" / "deck.json"
    path.parent.mkdir(exist_ok=True)
    path.write_text(json.dumps(cards))


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "deck":
        deck()
        sys.exit()
    if cmd == "picks":
        from collections import Counter

        from pad import db as dbmod
        from pad import util
        n = Counter(json.loads(v)["student"]["pick"] for (v,) in dbmod.connect().execute(
            "SELECT value FROM image_facts WHERE attr = 'student_ab' AND source = 'human'"))
        k, d = n["prefix student"], n["prefix student"] + n["stored qwen3-vl"]
        lo, hi = util.ci(k, d) if d else (0, 1)
        # step 7's bar: the swap is booked if the student's lower bound is >= 0.4
        print(f"{dict(n)} | student of the decided {k}/{d} = {k / max(d, 1):.2f} [{lo:.2f}, {hi:.2f}]")
        # futility: the fewest of the cards still unlabelled it must win, every one decided,
        # for the bar to be reachable; against its share so far that is how far off it is
        left = len(json.loads((dbmod.STORE / "student_ab" / "deck.json").read_text())) - sum(n.values())
        need = next((w for w in range(left + 1) if util.ci(k + w, d + left)[0] >= 0.4), None)
        print(f"{left} cards left; the bar needs {need} of them won" if need is not None
              else f"{left} cards left; the bar is out of reach")
        sys.exit()
    if cmd == "data":
        for t in (("qwen3-vl",) if FULL else ("merged", "qwen3-vl")):
            data(t)
    elif cmd == "tokens":
        tokens("qwen3-vl")
    elif cmd == "train":
        train(sys.argv[2], sys.argv[3])
    elif cmd == "score":
        score()
    elif cmd == "full":
        import subprocess
        subprocess.run([sys.executable, __file__, "train", "qwen3-vl", "prefix"] + sys.argv[2:], check=True)
        score()
    elif cmd == "patch":
        # todo/145's gate: the grid, then the arm, each in its own process -
        # SigLIP2 held in this one left the LM 3.1 GB short and it OOM'd
        import subprocess
        subprocess.run([sys.executable, __file__, "tokens"], check=True)
        subprocess.run([sys.executable, __file__, "train", "qwen3-vl", "patch"] + sys.argv[2:], check=True)
        score()
    elif cmd == "all":
        # one process an arm: the LM's memory goes back before the judge loads
        import subprocess
        for t in ("merged", "qwen3-vl"):
            for a in ("prefix", "text"):
                subprocess.run([sys.executable, __file__, "train", t, a] + sys.argv[2:], check=True)
        score()
