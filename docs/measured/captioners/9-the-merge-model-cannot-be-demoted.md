# § 9. The merge model cannot be demoted, and `attrs` is 68 days not 14 (2026-09-02)


Entry 3's remaining question was whether a 0.6-4B model can write two sentences
and fill eleven enum fields as well as `qwen-daily` (Qwen3.6-35B-A3B). Measured
`blind=True` over the **whole 826-subject `opus` set** (809 scorable), each arm
re-running `attrs.run` on the same rows, subject scored at the 12-word budget:

| merge model | calls/min | subj@12 | vs qwen-daily (paired, 5k bootstrap) | parse failures |
|---|---|---|---|---|
| `qwen-daily` 35B-A3B (llama.cpp) | 7.1 | **0.414** | — | 0 |
| `qwen3:1.7b` (ollama) | 58.6 | 0.375 | **-0.040, CI [-0.074, -0.006]** | 17 (2.0%) |
| `qwen3:4b` (ollama, n=200) | 41.0 | 0.374 | -0.043, CI [-0.086, +0.000] | 0 |

**Ruled out.** The 1.7B is 8.2x the rate and loses real accuracy — the CI
excludes zero on the full set, where the n=200 first read could not resolve it.
It also fails to parse 2% of rows (truncated JSON at `max_tokens` 600), and
those rows would stay pending forever, which is the immortal-failure trap the
pipeline rule exists for. `qwen3:4b` is worse *and* slower than `qwen3:1.7b`,
which is § 2d's size condition showing up again in the merge model.

**Routing does not rescue it.** Splitting by how many captioners corroborate
the merged caption (`bench.agreement`, the § 2e signal) leaves the gap flat:
-0.040 CI [-0.074, -0.007] on the 755 images with >=2 corroborators, -0.037 on
the 54 with one. The 35B is not earning its keep only on the hard rows, so
there is no cheap stratum to hand to a small model.

**The number that matters more.** `qwen-daily` answers 7.1 calls/min, measured
over 873 consecutive images with nothing else on the card. 693,498 pending rows
is **68 days**, not the two weeks entry 3 claimed. No model on this shelf closes
that: at 58.6 calls/min the 1.7B is still 8.3 days *and* worse. The only lever
left on `attrs` is fewer rows - entry 8's tiering, which drops
`hf:opengameart`'s 264k (38% of the corpus, 40% of it with no determinable
subject) from the subject question entirely.

**Two small things fixed on the way.** `attrs.ask` now sends
`reasoning_effort: "none"`: ollama ignores both `chat_template_kwargs` and its
own `think: false` over the OpenAI route, so qwen3 spent the whole 600-token
budget reasoning and returned `content=""` with the answer in a `reasoning`
field - the same failure `enable_thinking` was added for, one endpoint over.
llama.cpp ignores the unknown key, so one body serves both. And `pad run`
takes `--lane cpu|gpu`: the GPU lane's LLM stages are deliberately exempt from
`gpu_busy`, so without it they swap a 9GB model in and out underneath an ad-hoc
caption pass.
