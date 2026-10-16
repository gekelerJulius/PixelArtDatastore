# § 14ja. Qwen3-VL-4B Q8 names the subject as well as the 8B and is not worse on the owner's whole-caption cards (0.58 [0.42, 0.73] of 43), +0.004 [-0.031, +0.040] on a ±0.042 bar, at 1.49x its rate, and serves `qwen3-vl` from 2026-10-16; the 2B is 2.0x and -0.070 [-0.110, -0.031]; the 8B at Q4_K_M is level and no faster (2026-10-15)

todo/139, after § 14iz. § 14iz put the student's limit on its input, one
pooled vector, so this tries the other way to a faster `caption-qwen3-vl`:
a smaller or lower-bit model that still reads the pixels.
`probes/cheap_teacher.py`.

## What ran

* Each candidate was served by `probes/serve-gguf.sh` on its own port, with
  the production entry's flags: the `build` binary, `-np 6 --kv-unified`, q8
  KV, `-c 12288`, `-ngl 99`.
* Each one captioned the corpus ruler (547 rows) with the stage's own
  `prepare()`, `prompt_for()` and `max_new=160`.
* `bench.card` sampled the card throughout. The pipeline was stopped.
* The subject was read with `bench.judged` on `--set corpus`, seed 139,
  through llama-swap's qwen3-vl as the judge.
* The reference is the 8B Q8 re-generated in this same harness. The stored
  captions were written under older prompts. Against them, the re-generated
  8B is -0.005 [-0.018, +0.007], which is the harness's own noise.

| model | img/min | x 8B | card | peak VRAM | words | subject [95%] | against the 8B (re-generated) | against stored qwen3-vl |
|---|---|---|---|---|---|---|---|---|
| 8B Q8 (production) | 240.4 | 1.00 | 91%, 181 W | 11.1 GB | 20 | 0.771 [0.733, 0.806] | | -0.005 [-0.018, +0.007] |
| 8B Q4_K_M | 232.7 | 0.97 | 91%, 190 W | 7.9 GB | 25 | 0.788 [0.751, 0.821] | +0.016 [-0.013, +0.048] | +0.011 [-0.020, +0.042] |
| **4B Q8** | **357.4** | **1.49** | 89%, 177 W | 7.1 GB | 23 | **0.775 [0.737, 0.809]** | **+0.004 [-0.031, +0.040]** | -0.002 [-0.038, +0.035] |
| 2B Q8 | 483.3 | 2.01 | 84%, 157 W | 4.5 GB | 32 | 0.701 [0.661, 0.740] | -0.070 [-0.110, -0.031] | -0.075 [-0.117, -0.037] |

The ±0.042 bar is § 14iz's: it is the 8B's whole margin over the noun text.

* **The 4B passes the TOST** against both references. It is the only
  candidate that is both faster and level.
* **The 2B fails.** It loses about 0.07 of the subject, more than the
  student did (-0.037).
* **Q4_K_M buys no rate.** In a 4B run the slots spent 465 s decoding against
  62 s in prompt eval (image included), so the time is in decode. With six
  slots batched that decode is not bound by weight bandwidth, so halving the
  bits does not halve it. The 8B's own split was lost to a log the bench
  overwrote. What Q4_K_M frees is 3.2 GB of VRAM.

The rate is 547 rows, not a soak.

## What it decides

* **The scene backlog:** at the pipeline's 193 img/min for the 8B, the 4B
  would be about 287. The 526,912 scene rows would take about 31 h against
  46 h. That saves about 15 h, a third of what the student would save. The
  pixel reader stays.
* **The subject is not the whole caption:** the owner's read of the student
  was that it misses small details. So the 4B gets the student's ruler: 149
  blind whole-caption cards against stored qwen3-vl on the same gated scene
  rows (`probes/cheap_teacher.py deck`, `ab:teacher4b`, 205 in `/label`
  behind `ab:student`). The bar (the owner's, 2026-10-16) is that the 4B is not
  measurably worse. It fails once the upper bound on its share of the decided is
  under 0.5, and passes at 60 decided if that has not happened, quoting the
  lower bound (`picks`).
* **One llama-swap entry serves three stages** (CLAUDE.md). Moving the
  `qwen3-vl` entry to the 4B would move `attrs` and `artist-focus` too,
  unless those stages are retired first (entries 141 and 144) or the 4B gets
  an entry of its own. Either way it needs a vision soak before it is
  adopted.

## The owner's cards (2026-10-16)

On 44 of the 149 `ab:teacher4b` cards, the 4B won 25, stored qwen3-vl won
18, and 1 was a tie. The 4B's share of the decided is **0.58 [0.42, 0.73]**.
The bar was "not measurably worse": fail once the upper bound is under 0.5,
pass at 60 decided. The deck was closed at 43 decided, because even losing
all 17 cards still needed would have left the 4B at 25 of 60, upper bound
0.55, so nothing could fail it (`probes/cheap_teacher.py picks`). For
contrast, the prefix student was 0.33 [0.22, 0.45] on the same rows
(§ 14iz). **The 4B passes the whole caption as well as the subject.**

## The vision soak (2026-10-16)

The stage's own next 20,000 pending rows, in its gate and scene-first order,
went through a llama-swap entry of its own, `qwen3-vl-4b` (the production
flags, -np 6). Nothing was written to the store. The result: 62.8 min at
**318.5 img/min** (card 89%, 181 W, 7.1 GB peak), **0 of 20,000 requests
failed** (upper bound 0.00018), no empty texts, and no abort in
`llama-server.log` (`probes/cheap_teacher.py soak`). That is 1.32x the 8B's
240.4 standalone, lower than the ruler's 1.49x on the pending rows' own
images.

## The switch (2026-10-16 18:10 UTC)

The owner chose the whole switch. The shared `qwen3-vl` llama-swap entry
serves the 4B (alias `qwen3-vl-4b`, the same flags), and `attrs`,
`neighbours` and florence2 are retired, so only `caption-qwen3-vl` and
`artist-focus` use it. The 8B stays as the entry `qwen3-vl-8b`:
`bench.JUDGE_MODEL` asks it, because every judged subject number here and
before was read by the 8B and a judge that moves moves the ruler. The stage
keeps writing `model = 'qwen3-vl'`; `captions.created_at` after the switch
marks the 4B's. `pipeline.LLM_MB` went from 9000 to 7200 (the soak's peak
7,107 MiB).

**`artist-focus` on the 4B, its text path.** The 300 distinct post texts over
`FOCUS_MIN` that the 8B already distilled, seed 144, asked again
(`probes/focus_4b.py`):

| | says NONE where the stored 8B did, and not where it did not | word Jaccard of the non-empty pairs |
|---|---|---|
| 8B re-run (noise floor) | 0.993 [0.976, 0.999] | 0.934 |
| 4B | **0.947 [0.915, 0.969]** | 0.612 |

The bar was the lower bound clear of 0.9 (todo/144), which it is. The 4B
rewords where the 8B extracts. That is acceptable for a field that conditions
text, but it is not the same answer, so a row's `artist_text` changes style at
the switch.

Probes that ask `attrs.MODEL` without a model now get the 4B. Only the
judge is pinned to the 8B.
