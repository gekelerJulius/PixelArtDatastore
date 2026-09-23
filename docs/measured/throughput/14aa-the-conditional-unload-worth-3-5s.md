# § 14aa. The conditional unload is worth 3.5s a chunk, not 8 (2026-09-05)


TODO entry 20 replaced `attrs`' end-of-chunk `unload()` with a conditional one
(`pipeline._evict_llm`) and estimated the ceiling at ~3% of the stage, from an
~8s reload against a 4.1-minute chunk. Measured, with the pipeline stopped and
`attrs` run directly on its own pending rows - the scheduler will not reach
`attrs` for hours while `artist-focus` has 370k rows and is cheaper, and the
unload only ever lived in `attrs.run`:

| | s/chunk of 64 | model loads |
|---|---|---|
| `unload_after=True` | 58.2 | 0 |
| `unload_after=False` | 61.9 | 6 |
| **paired difference** | **3.54s [3.03, 4.05]** | 1 per unload |

**1.50% of a 256-row chunk [1.29, 1.72]**, so over the 511,713 rows `attrs`
still owes it is **about 2 hours of the 5.4 days**. Half the estimate, and the
estimate was the reload time: llama-swap brings the 9GB back in 3.5s, not 8.
The change stays - it is free and already deployed - but it is not a lever.

**Read the load column before the timing column.** The reload is paid by the
chunk *after* the unload, not by the one that issued it, so an interleaved
A/B/A/B attributes it to the wrong arm and the paired difference comes out
**negative** (-3.54s, the same number with the sign flipped). The first pass ran
the arms back to back, which attributes it correctly, and got +4.0s - but with
four chunks an arm that was +-4.4, a difference inside its own spread and
confounded with a cold first chunk. Both readings are the same measurement; the
loads-per-chunk count is what says which arm is which, and it is unambiguous.

**Count loads from a byte offset, not with `grep -c`.**
`/home/juli/llm/logs/llama-server.log` rotates, and the first pass
reported **-13** loads across an arm because of it.

**Repro** (~13 minutes of card, and it writes real `attrs` rows):

```bash
systemctl --user stop pad-pipeline.scope
./gpu-job.sh entry20b env PYTHONPATH=$PWD .venv/bin/python probes/entry20b.py
```
