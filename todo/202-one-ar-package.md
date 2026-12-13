# 202. One AR package in pad/gen for L4, L2, G9 and the chain

* **Status quo** - `scratchpad/l4_ar.py`, `l2_ar.py`, `g10e_flow.py`, `l4_chain.py` and `l2_show.py` each carry
  their own copy of the train loop, 30-min/10-min checkpoint clock, stop file, EMA, bench, eval and sheet code.
  There are 174 scratchpad scripts, and env vars configure every run (the gen refactor removed exactly this from
  Iris).
* **Improvement** - `pad/gen/ar/`: one net class with a scale argument, one bench, one train loop, an eval that
  calls `probes/gen_metrics.Suite`, and TOML recipes checked on load and on resume. Yardstick: L4 and L2 resume from
  today's checkpoints with identical held-out CE, and the scratchpad copies are deleted.
* **Code ready** - no. Same worktree cutover as the gen package refactor.
* **Time** - ~4 h of code, CPU only. Cut over at a restart, never while a queue still runs the old files.
