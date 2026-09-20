# § 14ah. The 45-hour qwen3-vl backfill, argued and killed on a 6-minute ablation (2026-09-06)


TODO entry 24 has carried this line for two days: "the remaining 497,317 images
are 45 hours of card, which is the largest unbooked GPU number on this file and
the one nobody has argued for or against". Here is the argument.

**First, a coverage split nobody had looked at.** Of the 68,452 `merged`
captions `attrs` has written, **66,100 - 96.6% - had no `qwen3-vl` caption to
merge**. Of the 866 `gt-opus` ruler subjects, **846 do**. So § 12b's "+0.111
[+0.065, +0.155] for the merge on tier-0 rows" was measured on a population that
is the exact complement of the one the stage is running on, and the direction of
that mismatch is unknown until it is asked. Only 7 ruler images lack a qwen3-vl
caption *and* have a merge, so the question cannot be answered by subsetting the
ruler - it has to be answered by ablation.

**`PAD_ATTRS_SKIP` drops a captioner from the merge**, which makes the ablation
two lines in `build_prompt` and a `pad bench caption merged` run per arm. Both
arms over the same 400 ruler images, `blind=True`, paired per image:

| metric | n | with `qwen3-vl` | without | McNemar | 95% CI on the difference |
|---|---|---|---|---|---|
| subj | 372 | 0.527 | **0.535** | 28/31, p=0.795 | **[-0.050, +0.035]** |
| subj@12 | 372 | 0.460 | **0.489** | 25/36, p=0.200 | **[-0.070, +0.014]** |

**The source is worth nothing to the merge, and that is bounded, not shrugged.**
The point estimate is *negative* on both metrics - the merge is slightly better
without qwen3-vl - and the interval excludes any gain above **+0.035 subj** and
**+0.014 subj@12**. Against entry 0's recaption, which moved the same metric
+0.085 to +0.160 on five slices (§ 14t), the *most* this 45-hour pass could buy
the merge is a quarter of the smallest of those, and the best guess is zero.
Cost of finding out: **6 minutes of card**, two arms of 400 rows, on a question
that had been sitting at 45 hours.

**What it does not kill.** The merge is the largest consumer of a qwen3-vl
caption but not the only one: entry 24's `agree:qwen3-vl` separates 3.8% of tag
pairs at 0.842 accuracy and that coverage *is* linear in the backfill, and § 12's
tier boundary moves to >=2 only where a third opinion exists. Both are features
of entry 5's ensemble, which the neighbour vote already took to 0.8038 (§ 14z).
Neither is worth 45 hours on its own, and neither was ever the reason the number
was on the file - the merge was.

**The number is also now 62 hours, not 45**, because entry 31's split added
192,128 lpc cells with no caption of any kind (§ 14ag). A pass whose value is
bounded at +0.035 does not get 62 hours while `attrs` has 445,035 rows pending.

Repro:

```bash
systemctl --user stop pad-pipeline.scope
env PYTHONPATH=$PWD .venv/bin/python probes/qwen_ablate.py 400
./run-all.sh
```
