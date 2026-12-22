# How to measure: bounds, samples, labels, rates

Read before quoting a number, booking a long pass, or blaming a stage's speed. The short form is in
[CLAUDE.md](../../CLAUDE.md).

**"No significant difference" is not a result until it has a bound.** Only a
minimum detectable effect or a TOST tells "absent" from "the probe is blind".
Quote the bound and what it is a fraction of, never the p-value alone: the
llama.cpp preprocessing swap was equivalent within ±0.005 cos, a thirteenth of
what a wrong subject costs (docs/measured/throughput.md § 14s).

**A kill-gate is measured on a sample before the pass it gates is booked.** If
an entry's yardstick can be asked of a few hundred rows, it is not blocked on
anything: entry 23 waited for a 4h30m re-tag and was killed by one 400-element
forward pass (docs/measured/tag-verification.md § 14u).

**Check what the label means before quoting an AUC on it.** On
`verify.triples(source='tags')`, "true" means "the tagger wrote it", so a
scorer built on the tagger's threshold separates by construction: 0.8546
pooled, **0.3382** on the non-circular subset. Quote that subset.

**Throughput is a requirement.** The corpus is about 8M live images
(`./status.py` has today's count; a count in a comment is the corpus a rate was
measured on) on one 4070: 0.145 s/image is 13 days, 4.65 s/image is 14 months.
Before adding or changing a stage, measure its rate and say what it implies
corpus-wide. Keep decode and preprocessing off the thread that waits on the GPU
(`util.tmap`), and prefer reusing stored vectors over re-reading files.

**A rate is not a measurement without the card's utilisation beside it.** The
captioner sat at a stable 85 img/min at 45% and 135 W; its llama-swap entry
had put a third of the layers on the CPU, and `-ngl 99` made it 200
(docs/measured/throughput.md § 14f). The LLM flags live in another repo,
`/home/juli/llm/llama-swap.yaml`: read `logs/llama-server.log`'s
`print_timing` against `nvidia-smi` before blaming the model. Check the
build's age before theorising about its behaviour:
`git -C /home/juli/llama.cpp-head rev-list --count HEAD..origin/master`
(`llama.cpp-head` is the served build; `/home/juli/llama.cpp` is retired and
answers wrong). A day went into an upstream bug fixed a day after our cut
(§ 14cc).

**One llama-swap entry serves two stages, so bench a config change on every
path it touches.** `caption` and `artist-focus` share `qwen3-vl` on purpose,
so the card does not swap models as lanes alternate. `-np 8` ran 480 text rows
cleanly and segfaulted on the first image (§ 14g): text is not a proxy for
vision, and 200 images are not a soak. `concurrencyLimit`, `-np` and
`attrs.PARALLEL` (which `caption` imports) are one number in three places;
llama-swap 429s the surplus instead of queueing it.

**A phase that prints nothing is a phase nobody measures.** Anything that can
run for minutes says where it is: five silent hours of `variants.group` looked
exactly like a lock wait.

* **A slow stage is guilty until the scheduler is cleared.** Run the stage's
  own runner in a loop first: `embed-text` was 53.8 rows/s in the pipeline and
  147 alone, the gap all `align`'s pending probe (docs/measured/bookkeeping.md
  § 10c).
