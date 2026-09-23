# § 14. Why `attrs` is 7.1 calls/min, and what has never been measured (2026-09-03)


**The rate is explained by where the weights are, not by how big the model is.**
`qwen-daily` (Qwen3.6-35B-A3B, UD-Q5_K_M) is served with `--n-cpu-moe 36`: all
layers are on the GPU (`-ngl 99`) but the expert FFNs are in system RAM. A MoE
with 3B active parameters is cheap only when reading those experts is cheap;
here each decoded token is arithmetic on 8 P-cores. The evidence that this is
compute-bound and not bandwidth-bound is already on record and was misread as a
disappointment rather than a diagnosis:

| configuration | rate | source |
|---|---|---|
| `-np 1` (one slot, what runs) | 7.1 calls/min on `attrs` | § 9, 873 consecutive images |
| `-np 8` (eight slots) | 32 -> 38 calls/min, **+18%** | `attrs.PARALLEL` comment; the build then aborts |
| `--n-cpu-moe` sweep, tg128 | 44 -> 37.9 t/s, 40 -> 34.6, **36 -> 42.2**, 32 -> 38.4, 28 -> 38.4 | llama-swap.yaml |

Eight concurrent requests are eight times the work for the same 8 cores, so
batching only amortises a memory read it is not waiting on. **+18% is the
ceiling for any serving change applied to this model**, and that is a property
of the offload, not of llama.cpp, vLLM or the request shape. A model resident
in the 12GB inverts the constraint - batch-1 decode becomes bandwidth-bound,
weights are read once per batch rather than once per request, and continuous
batching scales close to linearly. **This is why the serving-stack question and
entry 15's "what should the call cost" question are one question.**

**vLLM, checked rather than assumed.** It has no `--n-cpu-moe` equivalent;
MoE-expert-aware CPU offload is llama.cpp's one unique trick, and
vllm-project/vllm#33869 and #38256 are open RFCs, not features. So vLLM cannot
serve `qwen-daily` on a 4070 at all. Where it applies: `response_format:
{"type": "json_schema"}` is the same field over the OpenAI route, so
`attrs.ask` needs no edit; xgrammar compiles the grammar and masks on the GPU
where llama.cpp samples GBNF per token on the CPU, which is the same axis
entry 0 found dominant on the vision side; and sleep mode level 1 (weights to
CPU RAM, ~90% of VRAM released, sub-second wake) is what would let it share a
12GB card with SigLIP2 and Florence-2 the way `attrs.unload()` does today.

**What has never been measured, and should be first.** The prefill / decode /
grammar split of the 8.4s. `logs/llama-server.log` and its rotation were
searched for attrs-sized requests: **zero prompts above 800 tokens**, so the §
9 pass did not go through this server and the split has never been read off
`print_timing`. It is three runs over the same rows - schema on, schema off,
prompt truncated to the fixed blocks - and about 15 minutes of card. Every arm
in entry 15 is priced by its answer.

**One shape worth knowing before anyone reaches for prompt caching.**
`attrs.PROMPT` interpolates `{artist_rule}` and `{sources}` *before* its
largest fixed block, so the common prefix across rows is the opening paragraph
and nothing else. Prefix caching buys approximately zero as the prompt is
written today; making it pay means moving the per-row slots to the end, which
is a prompt change and therefore owes TODO entry 15's yardstick.
