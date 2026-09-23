# § 14c. The `attrs` call is prefill-bound, not decode-bound (2026-09-03)


§ 14 said the prefill / decode / grammar split of the 8.4s had never been read
off `print_timing`, and that it needed the card. Two thirds of it did not: the
prompt is reproducible on CPU and **the output is still in the database**, so
both token counts can be measured exactly and only the rate they are divided by
is borrowed.

`attrs.prompt_for` was a closure inside `run()`; it is `attrs.build_prompt(db,
row)` now, for no reason other than that a measurement cannot call a closure.
Counts are with the `Qwen3-Embedding-0.6B` tokenizer - same family and vocab
as the merge model, and this is a ratio, not a billing statement.

**The prompt, on 200 sampled pending rows:**

| | tokens | share |
|---|---|---|
| mean prompt | 1110 | |
| shared with the *previous* prompt (what llama.cpp's slot already reuses) | 363 | 32.7% |
| all literal text in `attrs.PROMPT` | 612 | 55.2% |

min 976, max 1259 - the corpus is remarkably uniform here, because the variable
part is two short captions and a facts block, not an artist's essay.

**The output, on 400 rows `attrs` has already answered**, reconstructed as the
JSON the schema forces: **131 tokens**. That is the number that reframes the
entry. At the `--n-cpu-moe 36` sweep's 42.2 t/s, 131 tokens is **3.1s of the
8.4s (37%)**, which leaves **5.3s for prefill** - and only 747 of the 1110
prompt tokens are actually processed, the other 363 being cached, so prefill is
running at roughly **141 tok/s**.

**A prefill slower than decode is the `--n-cpu-moe` diagnosis, again.** On a
resident model prefill is one big matmul and runs 10-30x decode; here the
expert FFNs are in system RAM for prefill exactly as they are for decode, so
the batch buys nothing and 1110 tokens cost more than the answer does. Three
consequences, and they reorder entry 15's arms:

* **Splitting the JSON schema off the caption (arm 3) attacks 37% of the call.**
  Removing the constrained decode *entirely* is a 1.6x ceiling. It was the
  arm this list expected most from, on entry 0's analogy, and the analogy does
  not hold: the vision stage decoded eleven fields against a one-sentence
  alternative, where this one already decodes only 131 tokens.
* **A VRAM-resident model wins on the half nobody was looking at.** 1110 tokens
  of prefill on a 4070 is fractions of a second against 5.3s, before any
  batching. Entry 15's hoped-for 5x is mostly prefill, which also means it
  does *not* depend on the batching argument being right.
* **Prompt order is worth about 20%, on the model we already have.**
  `attrs.PROMPT` interpolates `{artist_rule}` and `{sources}` before its
  largest fixed block, so the run of tokens common to consecutive rows stops
  early - 363 where 612 is available. Moving every literal into one prefix and
  every interpolation after it takes the processed prefill from 747 tokens to
  498: **1.77s, or 21% of the call**, for a prompt edit and no new stack. Not
  free: it is a different prompt, so § 12b's +0.111 would have to be re-scored
  on the `opus` set before it counts.

**The decode rate is no longer borrowed from the sweep.** `qwen-daily` appears
once in `logs/llama-server.log.1` (2026-09-03 01:51) and its own `print_timing`
reads `eval time = 165.59 ms / 8 tokens (42.27 tokens per second)` - the same
42.2 the `--n-cpu-moe` sweep found, now from the merge model rather than from a
`tg128` bench. Eight tokens is a thin sample and it carries no grammar, so it
corroborates rather than settles.

**What is still missing.** No prompt above 682 tokens has ever reached that
server (the token-count histogram over both log files tops out there, and those
are `qwen3-vl`'s), so prefill at attrs' 747-token working size is still
inferred as "whatever is left of the 8.4s" rather than read. llama.cpp also
masks GBNF tokens on the CPU, so real decode is somewhat slower and real
prefill somewhat faster than 3.1 / 5.3. The split moves; the ordering does not,
and the ordering is what the entry turns on - 1110 in against 131 out is not a
decode-bound call under any sampling overhead. One `print_timing` line from one
live `attrs` call closes it.

**Prefix reuse is real and the server reports it.** llama-server picks a slot by
longest-common-prefix and logs the fraction: `selected slot by LCP similarity,
f_sim_best = 0.331`. That is the caption lane, but it is the same mechanism the
363/1110 = 32.7% above assumes, and it confirms the assumption is about a
feature that is on rather than one that would have to be enabled.
