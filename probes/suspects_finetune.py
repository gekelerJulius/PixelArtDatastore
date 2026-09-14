"""Does a fine-tuned image tower beat the stored SigLIP2 vector under the head?

TODO entry 49, booked by the model search of 2026-09-13. § 14cu found two very
different frozen embedders plateau at the same AUC, which a fine-tune is the
test of: LoRA on SigLIP2's vision tower with a linear reject head, trained on
the answered cards' *cleaned* files - every card has one (11,459 of 11,459),
so both classes are embedded from the same kind of file and the tower cannot
learn the cleaner instead of the verdict (`suspects.orphans`).

Same folds as `probes/suspects_search.py` (one seed: a fold is ~15 minutes of
card), and the same yardstick. Two scores per test card:

* `head` - the fine-tuned tower's own linear head;
* `lgbm` - the search's tuned LightGBM over [scalars, fine-tuned vector], fitted
  on the fold's training cards. This is the one that could enter the round
  loop: a frozen tower writes a vector table once, and rounds refit the head.

The epoch is chosen on a 10% slice of each fold's *training* cards, never on
its test cards.

    ./gpu-job.sh suspects-ft env -u PYTHONPATH PYTHONPATH=. .venv/bin/python -m probes.suspects_finetune
    # shape check on the E-cores while the pipeline holds the card:
    taskset -c 8-19 env -u PYTHONPATH PYTHONPATH=. PAD_DEVICE=cpu .venv/bin/python \\
        -m probes.suspects_finetune --limit 96 --epochs 1 --batch 4 --folds 1
"""
import argparse
import json
import os
import time

import numpy as np

from pad import db as dbmod
from pad.clean import DERIVED
from probes import suspects_search as search

OUT = dbmod.STORE / "suspect_finetune_oof.json"


def files(db, ids):
    live = dict(db.execute("SELECT id, clean_path FROM images WHERE clean_path IS NOT NULL"))
    return [live.get(int(i)) or os.path.join(DERIVED, f"{int(i)}.png") for i in ids]


def refit():
    """The boosted half again, from the saved fold vectors and the search's
    tuned parameters: no card, seconds a fold."""
    db = dbmod.connect()
    ids, X, y, uni = search.load(db)
    tuned = json.loads(search.OOF.read_text())
    row = {int(i): k for k, i in enumerate(ids)}
    result = json.loads(OUT.read_text())
    result["lgbm"] = {}
    for f in range(5):
        path = dbmod.STORE / f"suspect_finetune_fold{f}.npz"
        if not path.exists():
            continue
        c = np.load(path)
        pos = {int(i): k for k, i in enumerate(c["ids"])}
        test = {int(i) for i in c["test"]}
        tr = [row[i] for i in pos if i not in test]
        te = [row[i] for i in pos if i in test]
        Xf = lambda rows: np.hstack([X[rows, :-search.VDIM],               # noqa: E731
                                     c["V"][[pos[int(ids[r])] for r in rows]]])
        p = search.lgbm(tuned["best"])(Xf(tr), y[tr], Xf(te), np.where(uni[tr], tuned["uw"], 1.0))
        result["lgbm"].update({str(int(ids[r])): float(q) for r, q in zip(te, p)})
        print(f"fold {f}: lgbm {search.metrics(p, y[te])}", flush=True)
    OUT.write_text(json.dumps(result))


def main():
    import sys
    if "--refit" in sys.argv:
        return refit()
    import torch
    import torch.nn.functional as F
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModel, AutoProcessor

    from pad.caption import prepare
    from pad.embed import IMAGE_MODEL
    from pad.util import tmap

    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--r", type=int, default=16)
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--limit", type=int)
    args = ap.parse_args()

    db = dbmod.connect()
    ids, X, y, uni = search.load(db)
    if args.limit:
        # a shape check: half uniform, or 5 stratified folds over ~8 uniform
        # cards fail on the split before anything worth checking has run
        rng = np.random.default_rng(0)
        k = np.concatenate([rng.permutation(np.flatnonzero(uni))[:args.limit // 2],
                            rng.permutation(np.flatnonzero(~uni))[:args.limit - args.limit // 2]])
        ids, X, y, uni = ids[k], X[k], y[k], uni[k]
    paths = files(db, ids)
    V = X[:, -search.VDIM:] / np.linalg.norm(X[:, -search.VDIM:], axis=1, keepdims=True)
    tuned = json.loads(search.OOF.read_text()) if search.OOF.exists() else {"best": {}, "uw": 1.0}
    dev = os.environ.get("PAD_DEVICE") or ("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16 if dev == "cuda" else torch.float32
    proc = AutoProcessor.from_pretrained(IMAGE_MODEL)

    def batches(rows, shuffle):
        order = np.random.default_rng(len(rows)).permutation(rows) if shuffle else rows
        chunks = (order[k:k + args.batch] for k in range(0, len(order), args.batch))

        def prep(chunk):
            got = [(r, im) for r in chunk if (im := prepare(paths[r])) is not None]
            return ([r for r, _ in got],
                    proc(images=[im for _, im in got], return_tensors="pt")) if got else None
        return (b for b in tmap(prep, chunks, 6) if b is not None)

    def embed_rows(model, rows):
        model.eval()
        got, out = [], []
        with torch.no_grad():
            for rs, px in batches(rows, False):
                f = model.get_image_features(pixel_values=px["pixel_values"].to(dev, dtype))
                f = f if torch.is_tensor(f) else f.pooler_output
                got += rs
                out.append(F.normalize(f.float(), dim=-1).cpu().numpy())
        return np.array(got), np.vstack(out)

    result = {"ids": ids[uni].tolist(), "y": y[uni].tolist(), "head": {}, "lgbm": {},
              "args": vars(args)}
    t0 = time.time()
    for f, (train, test) in enumerate(search.folds(y, uni, 0, V)):
        if f >= args.folds:
            break
        tr = np.flatnonzero(train)
        rng = np.random.default_rng(f)
        val = rng.choice(tr, max(1, len(tr) // 10), replace=False)
        fit = np.setdiff1d(tr, val)
        model = AutoModel.from_pretrained(IMAGE_MODEL, dtype=dtype).to(dev)
        model = get_peft_model(model, LoraConfig(
            r=args.r, lora_alpha=2 * args.r, lora_dropout=0.1, bias="none",
            target_modules=r"vision_model\..*\.(q_proj|k_proj|v_proj|out_proj|fc1|fc2)"))
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        head = torch.nn.Linear(search.VDIM, 1).to(dev)
        params = [p for p in model.parameters() if p.requires_grad]
        opt = torch.optim.AdamW([{"params": params, "lr": args.lr},
                                 {"params": head.parameters(), "lr": args.lr * 10}],
                                weight_decay=0.01)
        steps = args.epochs * -(-len(fit) // args.batch)
        sched = torch.optim.lr_scheduler.OneCycleLR(opt, [args.lr, args.lr * 10], total_steps=steps)
        yt = torch.tensor(y, dtype=torch.float32)
        best, state = np.inf, None
        for ep in range(args.epochs):
            model.train()
            n, t = 0, time.time()
            for rs, px in batches(fit, True):
                feat = model.get_image_features(pixel_values=px["pixel_values"].to(dev, dtype))
                feat = feat if torch.is_tensor(feat) else feat.pooler_output
                logit = head(F.normalize(feat.float(), dim=-1) * 10)[:, 0]
                loss = F.binary_cross_entropy_with_logits(logit, yt[rs].to(dev))
                opt.zero_grad()
                loss.backward()
                opt.step()
                sched.step()
                n += len(rs)
                if n % (args.batch * 50) < args.batch:
                    print(f"  fold {f} epoch {ep} {n}/{len(fit)} loss {loss.item():.3f}"
                          f" {n / (time.time() - t):.1f} img/s", flush=True)
            got, fv = embed_rows(model, val)
            with torch.no_grad():
                pv = torch.sigmoid(head(torch.tensor(fv, device=dev) * 10)[:, 0]).cpu().numpy()
            ll = float(np.mean(-(y[got] * np.log(np.clip(pv, 1e-4, 1)) +
                                 (1 - y[got]) * np.log(np.clip(1 - pv, 1e-4, 1)))))
            print(f"  fold {f} epoch {ep}: inner-val log loss {ll:.4f}"
                  f" ({time.time() - t0:.0f}s)", flush=True)
            if ll < best:
                best = ll
                state = ({k: v.detach().clone() for k, v in model.state_dict().items() if "lora_" in k},
                         {k: v.detach().clone() for k, v in head.state_dict().items()})
        model.load_state_dict(state[0], strict=False)
        head.load_state_dict(state[1])
        got, fv = embed_rows(model, np.concatenate([tr, test]))
        # the card's half of the fold, kept: the search's tuned head may not
        # exist yet when this runs, and refitting it on these is seconds of CPU
        # against a fold's re-run on the card
        np.savez(dbmod.STORE / f"suspect_finetune_fold{f}.npz", ids=ids[got], V=fv,
                 test=ids[test], head=head.weight.detach().float().cpu().numpy())
        pos = {int(r): k for k, r in enumerate(got)}
        with torch.no_grad():
            ph = torch.sigmoid(head(torch.tensor(fv, device=dev) * 10)[:, 0]).cpu().numpy()
        te = [r for r in test if r in pos]
        trr = [r for r in tr if r in pos]
        Xf = lambda rows: np.hstack([X[rows, :-search.VDIM], fv[[pos[r] for r in rows]]])  # noqa: E731
        w = np.where(uni[trr], tuned["uw"], 1.0)
        pl = search.lgbm(tuned["best"])(Xf(trr), y[trr], Xf(te), w)
        for r, a, b in zip(te, ph[[pos[r] for r in te]], pl):
            result["head"][str(int(ids[r]))] = float(a)
            result["lgbm"][str(int(ids[r]))] = float(b)
        yu = y[te]
        if 0 < yu.sum() < len(yu):
            print(f"fold {f}: head {search.metrics(ph[[pos[r] for r in te]], yu)}"
                  f"  lgbm {search.metrics(pl, yu)}", flush=True)
        OUT.write_text(json.dumps(result))       # a fold at a time: an interrupt keeps the rest
        del model, opt
        if dev == "cuda":
            torch.cuda.empty_cache()
    print(f"done in {time.time() - t0:.0f}s; scores in {OUT}")


if __name__ == "__main__":
    main()
