# § 14dj. Entry 15: literals first is 1.12x and names more subjects; dropping the schema is 1.19x and does not (2026-09-15)


`probes/attrs_arms.py`, three arms over the 648 `opus` subjects, all blind, the
pipeline's qwen3-vl entry at `attrs.PARALLEL` = 6, 12 warm-up calls unscored,
arms run back to back on an otherwise idle card; subj@12 paired by image
against base. Prefill/decode off llama-server's `print_timing` lines.

| arm | subj@12 | vs base | calls/min | card | prompt tok/call | decode tok/call |
|---|---|---|---|---|---|---|
| base (the old `attrs.PROMPT`, JSON schema) | 0.529 | - | 126.5 | 92% 193W | 762 | 58 |
| **order** (literals first, interpolations last) | **0.552** | **+0.023 [+0.006, +0.042]** | **141.3** | 95% 195W | **502** | 66 |
| plain (no JSON block, no schema) | 0.519 | -0.011 [-0.028, +0.005] | 150.5 | 95% 197W | 753 | 44 |

base's 126.5 reproduces § 14ai's 127, so the rows compare with it.

* **order is adopted** (`attrs.PROMPT`, 2026-09-15): 260 of 762 prompt tokens a
  call were a prefix the slot could reuse once the per-image text moved behind
  it - § 14c's 21% priced it on the old model, this is 34% of the prompt - and
  subject accuracy did not pay for it, it rose. The likely reason is that the
  trust order and the facts now sit next to the captions they rank, but that
  is a reading, not a measurement. Prefill throughput is flat (2,896 against
  2,919 tok/s), so the 1.12x is all tokens not sent.
* **plain is not adopted**: the schema split's ceiling was put at ~1.4x and
  measures 1.19x, for a subject change whose interval reaches -0.028 - a quarter
  of what the merge earns on the rows that keep it (+0.111, § 12b). The
  constrained decode costs 14 tokens a call, not a third of the call.
* The `tok/s/slot` the run printed (4-5) was the per-stream rate divided by
  `PARALLEL` a second time; the per-stream decode is ~24-30 tok/s. The line is
  fixed in the probe; nothing else read it.
