# § 14gk. Four scheduler bugs from one read of the pipeline: a lane asleep inside a transaction for 4h02m, and a stage pending 2,091,811 rows it would never take (2026-10-02)


A read of `pad/pipeline.py` and its stages for bugs, with the pipeline up.
Each is fixed where every caller routes through.

**A probe left its transaction open.** `step()` asks each stage's pending
query, and a SELECT opens a transaction. When no stage ran, nothing closed it,
and the lane slept 60s inside it. The cpu lane was `idle in transaction` for
**4h02m** and the measure lane for **1h33m**, which pins autovacuum and holds
every `CREATE INDEX CONCURRENTLY` behind a lane that is doing nothing. `loop()`
now rolls back after every `step()`.

**`neighbours` pended rows its runner refuses.** The stage's pending predicate
was "aligned"; `neighbors.flagged` takes only images whose best `align.cos` is
under the gate. **2,091,811** rows pended, 1.48M of them with no `align` row
at all, so a drained tail read as "pending by its query, but ran 0 rows" every
minute and the GPU lane never reached idle. `neighbors.FLAGGED` is the runner's
HAVING as a per-row predicate and `pipeline.EXTRA` adds it to the pending
query.

**A busy card parked the CPU stages under `--serial`.** With the card busy,
`step()` kept only `LLM_ONLY` stages. With `lane=None` that list also holds
the CPU lanes, so `clean` waited on a card it never touches. The filter now
holds back GPU stages only. `tests/test_pipeline.py` has the case.

**A re-clean kept two scores of the old pixels.** `clean --redo` cleared
`measured_at`, `aligned_at` and `reject_at` and left `medium_at` and
`tier_at`. `pix_conf` and `tier` are scores of the same vector, so the
captioners' gate went on reading an answer for pixels that no longer exist -
the stale-stamp failure of docs/measured/throughput.md § 14de. Both are cleared in the same UPDATE.

The fifth bug of the read is in the audit and has its own numbers:
docs/measured/duplicates.md § 14gj.

**Not measured:** how many rows carry a `pix_conf` or `tier` from before a
re-clean. Nothing was re-stamped; the fix covers re-cleans from here on.
