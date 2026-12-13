# Taking the GPU

Read before starting anything on the card, or a CPU bench beside a trainer. The short form is in
[CLAUDE.md](../../CLAUDE.md).

**Development work has the highest priority on this machine.** If a job would
finish sooner on the card, stop the pipeline and take it (owner, 2026-10-09).
A 4070 fits one model; sharing it means an OOM or a bench of contention.

```bash
systemctl --user stop pad-pipeline.scope   # ...work...
./run-all.sh                               # both jobs, idempotent
```

Leaving the pipeline down afterwards is the only real mistake; check
`./status.py` before you walk away. Every stage is resumable, so a stop costs
the in-flight chunk. `pad-scrape` is CPU and network, so leave it up;
`./stop-all.sh` also stops Postgres (sudo) and is for a shutdown or a
RAM-hungry guest, not development. llama-swap is a third holder of the card
and unloads on its idle timeout (`attrs.unload()` asks it to).

**Run development jobs detached, with `./gpu-job.sh`** (`setsid` +
`systemd-run --user --scope`). A plain background child dies with the
session's process group, and `nohup` does not help; that cost three runs.

```bash
./gpu-job.sh finetune-build .venv/bin/python -m pad finetune --build
tail -f logs/pad-job-finetune-build.log
```

**Queue generator runs through `pad/gen/jobs.py`, not a handoff script** (owner 2026-11-22). A run is a TOML spec in
`scratchpad/jobs/queue/` (priority, `after`, metric gates, `init`, preemptible via the harness stop file). The runner
(`python -m pad.gen.jobs start`) keeps one card job, stops and restarts the pipeline, and logs every start, pause,
eval and stall to `scratchpad/jobs/events.log`. A watcher is `python -m pad.gen.jobs wait --name N --what eval`.

**Checkpoint on a 30-minute clock of train time, not a step count:** one
overwritten `last.pt`, plus `best.pt` when the intermediate eval improves
(`probes/objects_m2f.py`'s `EVAL_S`). A 2,000-step eval was 1.8 h on EoMT-L,
so a run stopped at step 1,400 had saved nothing. A long pass checkpoints its
expensive half too (`finetune.TEXTCACHE`, § 14jl).
**Save `last.pt` before the eval, never after it:** an eval that crashes (links6's count check ran outside `no_grad`
and ran out of memory) then loses no training. `mdm.py`, `links_mdm2.py` and `links_mdm3.py` save first.
**Every eval saves a draw sheet and is read qualitatively** (owner 2026-11-19): links6's +120 min eval left none, and
the lost
subjects and speckle showed only on a CPU re-render. `pad/gen/harness.py` enforces all three, plus the stall rule and
`metrics.jsonl`.

**Reduced precision is the default; fp32 needs a reason.** Train under
`torch.autocast("cuda", torch.bfloat16)` (no `GradScaler`), load inference
models in bf16 (or the fp16 they ship in), and set
`torch.set_float32_matmul_precision("high")`. A loss that refuses autocast
(BCE) stays fp32 with a comment. The older probes' fp16 + `GradScaler` is not
a pattern to copy on this card.
**On a pre-Ampere card the dtype is `util.amp_dtype()`'s fp16, with a `GradScaler`.** A T4 (Colab's free GPU)
emulates bf16 at 2.1 TFLOP/s against 21.5 fp16 and 3.7 fp32 (`probes/amp_bench.py`), and `is_bf16_supported()` says
True there because it counts the emulation. `pad.gen.one3` and its judges take the dtype from it: bf16 here, and the
scaler is a pass-through. On a T4, one3_pyr8's step is 1.47 s eager in fp16 at batch 32 (11.5 GiB, no
checkpointing), with the loss finite and the scale never cut (`probes/amp_one3_step.py`); the home card does 0.83 s
compiled.

**FP8 is for inference of a big encoder whose output nothing has stored, and
only compiled.** torchao float8 with `layer.compile()` is +37% on SigLIP2
(97.3 against 71.1 img/s); eager it is 0.62x of bf16, and in training it ties.
**A stored embedder keeps the dtype that wrote its table**: FP8 SigLIP2 costs
-0.0110 [-0.0173, -0.0050] family top-1, and even bf16 -0.0060 against the
stored fp16. Check the output is finite before reading a rate: one PerRow
Linear made every vector NaN (docs/measured/throughput.md § 14il).

**A CPU bench does not need the card.** llama-swap is `taskset` to the 8
P-cores, so cores 8-19 are free: SigLIP2 does 55.9 img/min there, 9 minutes
for `EVAL_N` (§ 14b). Score a challenger there before arguing about it.

```bash
taskset -c 8-19 env PAD_DEVICE=cpu OMP_NUM_THREADS=12 .venv/bin/python -m pad bench embed ...
```

Give LightGBM an explicit `n_jobs` under that `taskset`: its default took 241 s
for a 2.8 s fit (§ 14ep).

`PAD_DEVICE` is read only in `util.device()`, which also falls back to the CPU
when the card is too full for a context. The stage models (`embed`, `caption`)
pass `fallback=False`, because a GPU lane quietly on the CPU looks alive.
