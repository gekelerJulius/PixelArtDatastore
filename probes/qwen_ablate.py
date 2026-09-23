"""Is the merge worth anything without its qwen3-vl source?

96.6% of the `merged` captions written so far had no qwen3-vl caption to merge
(66,100 of 68,452) while 846 of the 866 ruler subjects do - so § 12b's "+0.111
for the merge" was measured on a population the stage is not running on. This
runs both arms over the same ruler images and pairs them, because two aggregate
numbers three points apart over 400 rows say nothing on their own.
"""
import json, os, sys, time
from scipy.stats import binomtest

os.environ.setdefault("PAD_ATTRS_SKIP", "")
from pad import bench, db as dbmod

N = int(sys.argv[1]) if len(sys.argv) > 1 else 400
db = dbmod.connect()
ids, paths, truth, fam, _ = bench.evalset(db, N, source="opus")
where = f"id IN ({','.join(map(str, ids))})"


def arm(skip):
    import importlib
    os.environ["PAD_ATTRS_SKIP"] = skip
    from pad import attrs
    importlib.reload(attrs)
    t = time.time()
    for _ in attrs.run(db, where=where, redo=True, blind=True):
        pass
    got = dict(db.execute(
        "SELECT image_id, text FROM captions WHERE model='merged' AND image_id IN"
        f" ({','.join(map(str, ids))})"))
    print(f"  {skip or 'all sources'}: {time.time() - t:.0f}s", flush=True)
    return [got.get(i, "") for i in ids]


off = arm("qwen3-vl")
on = arm("")
json.dump({"ids": list(map(int, ids)), "truth": truth, "on": on, "off": off},
          open("probes/qwen_ablate.json", "w"))

for budget in (None, 12):
    keep = [k for k, t in enumerate(truth) if bench.subject_words(t)]
    h_on = [bench.subject_hit(on[k], truth[k], budget) for k in keep]
    h_off = [bench.subject_hit(off[k], truth[k], budget) for k in keep]
    b = sum(x and not y for x, y in zip(h_on, h_off))
    c = sum(y and not x for x, y in zip(h_on, h_off))
    name = "subj" if budget is None else f"subj@{budget}"
    print(f"{name}: n={len(keep)}  with qwen3-vl {sum(h_on)/len(keep):.3f}"
          f"  without {sum(h_off)/len(keep):.3f}"
          f"  differ on {b + c}  McNemar {b}/{c}"
          + (f" p={binomtest(b, b + c).pvalue:.3f}" if b + c else "")
          + (f"  95% CI on the difference "
             f"[{binomtest(b, b + c).proportion_ci().low * (b + c) / len(keep) - binomtest(c, b + c).proportion_ci().high * (b + c) / len(keep):+.3f},"
             f" {binomtest(b, b + c).proportion_ci().high * (b + c) / len(keep) - binomtest(c, b + c).proportion_ci().low * (b + c) / len(keep):+.3f}]"
             if b + c else ""))
