# How a challenger is measured


In this order. Every step before the last is minutes, and each one has killed
something.

1. **Which slot, and what does it beat?** No slot, no yardstick, no entry.
2. **Can it load at all?** For GGUF, ask the build that actually serves:
   `git -C /home/juli/llama.cpp-head rev-list --count HEAD..origin/master`, and
   grep the arch string in its `src/` and `tools/mtmd/`. **`/home/juli/llama.cpp`
   is the retired build and answers this question wrong** — it is 299 behind
   because it was abandoned at § 14q, and the wrapper has pointed elsewhere
   since. **And grep `build-new/bin/libllama.so` before building anything**:
   § 14cc left a build at today's master, so the arch a candidate needs is
   usually already compiled — `Spark-X2.5-4B` cost 40 minutes of rebuild for a
   directory that already had `spark2_5` in it (§ 14cd). A rebuild is 40
   minutes and is not free either way: the last one was worth 1.26x (§ 14s),
   the one after it was **-2.7%** and was not adopted (§ 14cc).
   For transformers: a pinned `transformers<x` is a hard no **for the
   pipeline** — it cannot coexist with the rest of the venv — but it is not a
   reason to leave the model unmeasured. A sidecar is five minutes:
   `python -m venv .venv-eagle`, `uv pip install --python .venv-eagle/bin/python
   transformers==4.57.1`, then one `.pth` in its site-packages naming the main
   venv's, so torch and everything else is shared and only transformers is
   shadowed. `.venv-eagle/bin/python -m pad bench caption <name> --set opus`
   scores it through the same harness (§ 14cd). What the pin *does* decide is
   whether a winner can become a stage.
3. **Licence.** Research-only weights cap what the corpus can ever be. Record
   it in the ledger even when benching anyway.
4. **Cost per image, times the corpus** (689,529 live on 2026-09-14). 0.145
   s/image is 50 hours; 4.65 s/image is 66 days. A rate is not a measurement without `nvidia-smi` beside it — the
   caption server sat at 85 img/min and 45% utilisation for two weeks and was
   200 img/min for a flag change (§ 14f).
5. **The kill-gate, on a few hundred rows.** If the yardstick can be asked of
   400 rows it is not blocked on a column, a migration or a card slot
   (§ 14u, § 14v). 500 images is the standard draw and a CPU-only embedder
   bench of that size is 9 minutes on cores 8–19 with the pipeline still
   running (§ 14b):
   ```bash
   taskset -c 8-19 env PAD_DEVICE=cpu OMP_NUM_THREADS=12 .venv/bin/python -m pad bench embed <name>
   ```
6. **Only then a corpus pass**, under `./gpu-job.sh`, with the pipeline stopped.

Two rules that decide how the result is written down: **a tie needs a bound**
(a TOST or a minimum detectable effect, quoted as a fraction of what a *wrong*
answer costs on the same scale), and **a scorer derived from the incumbent's
own threshold separates the classes by construction** — quote the
non-circular subset or the number is measuring the label.

Both rules have a script now, so neither is a judgement call:

```bash
probes/capgate.py qwen3-vl <challenger> -n 200   # slot 4: paired d, its 95%
                                                 # CI, the MDE at that n, and
                                                 # the split at 32px native
probes/embgate.py siglip2 <challenger> --set ~/Projects/TheKnownWorld/assets
```

`capgate` is what turned Eagle2.5's "ties the incumbent" into "+0.114 below
32px, -0.119 above it" (§ 14cd) — **run it before writing a tie down**, because
a pooled score on a corpus with a size condition is an average over two
different answers. `pad bench` itself now prints the rate and the card's
utilisation beside every score, so step 4 needs no separate run.
