"""Laya (a System One decision model) as a tag verifier, on verify.py's negative control.

TODO entry 85's kill-gate. The question is whether a 421M encoder answering
typed questions is worth anything on *our* text, and the negative control
answers it with no labels: score the tag an image carries and a tag stolen from
another image, take the AUC (pad/verify.py's docstring).

The state is the four independent caption instruments `verify.INSTRUMENTS`
names, so this is `agree` with a language model in place of string matching -
that is the comparison to read, and both are printed on the same rows. CPU
only: cores 8-19 are idle while the card works (docs/measured/throughput.md
§ 14b), and one forward pass answers both words of a pair at once.

    taskset -c 8-19 env PAD_DEVICE=cpu .venv/bin/python -m probes.layaprobe -n 200
"""
import argparse
import os
import time

import numpy as np

from pad import db as padb
from pad import verify

MODEL = os.environ.get("PAD_LAYA_MODEL", "convaiinnovations/laya")
QUESTION = "The image this text describes contains a %s."


def state(texts):
    """The instruments' opinions as one block, labelled by who said it."""
    return "\n".join(f"{m}: {texts[m]}" for m in verify.INSTRUMENTS if texts.get(m))


def scorer(agent, question=QUESTION):
    """A `verify.SCORERS`-shaped scorer over Laya's `noul` probability."""
    def score(db, rows):
        txt = verify._texts(db, [r[0] for r in rows])
        t, f, n = [], [], 0
        t0 = time.time()
        for i, _, w, fw in rows:
            s = state(txt.get(i, {}))
            if not s:
                # silence, not a low score - the mistake § 14p names.
                t.append(np.nan)
                f.append(np.nan)
                continue
            a = agent.system_one(s, {
                "t": {"type": "noul", "instructions": question % w},
                "f": {"type": "noul", "instructions": question % fw},
            })["answers"]
            t.append(a["t"]["noul"])
            f.append(a["f"]["noul"])
            n += 1
        score.rate = n / max(1e-9, time.time() - t0)
        return np.array(t), np.array(f)
    return score


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("-n", type=int, default=200, help="pairs")
    p.add_argument("--evalset", default="opus", choices=("opus", "tags"))
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--model", default=MODEL)
    p.add_argument("--question", default=QUESTION)
    p.add_argument("--against", default="agree,cosine",
                   help="comma-separated verify.SCORERS to print beside it")
    p.add_argument("--ensemble", action="store_true",
                   help="entry 5's logistic over verify.FEATURES, with and"
                        " without laya - the only number that says whether a"
                        " new instrument adds anything the six already have")
    a = p.parse_args(argv)

    import laya
    agent = laya.load(a.model, device=os.environ.get("PAD_DEVICE"))
    verify.SCORERS["laya"] = scorer(agent, a.question)

    db = padb.connect()
    if a.ensemble:
        rows = verify.triples(db, a.n, a.evalset, a.seed)
        for names in (verify.FEATURES, verify.FEATURES + ("laya",)):
            auc, (lo, hi), w = verify.ensemble(db, rows, names)
            print(f"{'+laya' if 'laya' in names else 'base ':6} AUC={auc:.4f}"
                  f"  [{lo:.3f}, {hi:.3f}]  n={len(rows)} pairs, out-of-fold")
            print("   " + "  ".join(f"{c}{x:+.2f}" for c, x in w[:6]), flush=True)
        return
    names = ["laya"] + [n for n in a.against.split(",") if n]
    print(f"{a.model}  {a.evalset} draw, n={a.n}, seed={a.seed}")
    print(f"question: {a.question}")
    print(f"{'scorer':16}{'AUC':>8}{'95% CI':>18}{'pairs':>7}{'dec':>7}{'acc':>7}")
    for name, auc, lo, hi, k, dec, acc in verify.rank(db, names, a.n, a.evalset, a.seed):
        print(f"{name:16}{auc:8.4f}   [{lo:.3f}, {hi:.3f}]{k:7d}{dec:7.3f}"
              f"{acc:7.3f}", flush=True)
    print(f"laya: {verify.SCORERS['laya'].rate:.2f} pairs/s "
          f"({os.environ.get('PAD_DEVICE') or 'auto'})")


if __name__ == "__main__":
    main()
