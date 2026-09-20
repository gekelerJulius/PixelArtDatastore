# The pipeline's own bookkeeping, the schema, and the test suite

Part of the measurement log; [the topic map](README.md) is one level up.

**One section is one file under [bookkeeping/](bookkeeping/); this file is the list.**
A section id is permanent and cited from the code, so a new section is a new file here under the next free id, and a wrong number is corrected by a later section, never by editing an old one.

| § | Claim |
|---|---|
| [10](bookkeeping/10-the-pipeline-s-own-bookkeeping-audited.md) | Four ways a row could never leave a pending set |
| [10b](bookkeeping/10b-the-scheduler-pays-7-8s-step.md) | The scheduler paid 7.8s a step to be told nothing changed |
| [10c](bookkeeping/10c-10b-s-memo-only-cached-zeros.md) | § 10b's memo cached only zeros; a floored stage is not zero (1.62x) |
| [11](bookkeeping/11-the-audit-s-three-leftovers-closed.md) | The audit's three leftovers, closed |
| [14bu](bookkeeping/14bu-entry-41-s-tall-fact-table.md) | Entry 41's fact table: 20.3M rows, 0.5 GB, one minute of insert |
| [14cb](bookkeeping/14cb-the-offline-suite-grabbed-card-again.md) | The offline suite grabbed the card again, one line below the fix |
| [14ds](bookkeeping/14ds-174-gb-full-disk-rejections-bytes.md) | 174 GB of a full disk was rejections' bytes, not their rows; `derived/` was 52% orphans and `rejects.meta` 2.0 GB of repeated prose; backups moved off the nvme |
| [14dt](bookkeeping/14dt-71-derived-re-encode-file-we.md) | 71% of `derived/` was a 1.01x re-encode of the original (326.5 GB); lossless WebP is 0.34x and *faster* to read, but `exact=True` or 4% of the `variants` hashes move; 105,495 originals were the same bytes twice (107.9 GB); 518 GB in all — retires entry 64 |
| [14du](bookkeeping/14du-the-pipeline-s-five-minute-oom.md) | `suspects._iso` oom-killed the pipeline 21x in a day: one 13.8 GB corpus matrix read three times, plus 14.5 GB of SQLite sorter that `ORDER BY` on a blob column builds in `temp_store=MEMORY`. 40 GB -> 10.5 GB peak; `dupes.sim_rows` sizes the chunk from a budget, not a constant |
| [14dv](bookkeeping/14dv-no-single-frame-represents-animation-gif.md) | every stage reads a GIF's frame 0 and nothing else, and 53% of animated GIFs have a frame below 0.95 cosine from it (21% below 0.80, where random corpus pairs sit at p50 0.62). A better *single* frame is worth +0.017 and is not the fix; GIF is 48% of our bytes and 11.2M unindexed frames |
| [14dw](bookkeeping/14dw-every-pending-set-anti-join-scans.md) | every pending set that is an anti-join scans the 5.67M-row done prefix of `images`: 3.2-8.3s a probe at 6.60M rows, where the four stages with a partial index cost 0.00s. `EXCEPT` is worse and `id DESC` starves re-pends; chunk multipliers buy back 10-25% of five stages, a marker column (entry 73, docs/redesign.md § 5) is the fix with a bound. The clean pool saturates at 8 workers, not 14 |
| [14dx](bookkeeping/14dx-the-web-viewer-s-cost-images.md) | the viewer is slow because `images` is 828 B a row and 5.5 GB wide, so every filter it offers is a full scan: `srcs_list()` was **22.4s on every grid render**, `/rejects` 45.2s, the dashboard's `pending_counts()` 169.5s. Two caches were the whole no-DDL fix; the rest is entries 70-72 |
| [14dy](bookkeeping/14dy-pca-256-dims-neighbour-set-recall.md) | `docs/redesign.md` § 6's PCA-to-256 gate **fails**: recall@16 0.7339 against 0.98, and \|dcos\| p50 0.0942 against 0.01 on a threshold whose whole range is 0.001 wide. `halfvec(1152)` alone; the centring confound is noted, not chased. The probe's own first run read all 5.6M vectors to use 200k |
| [14dz](bookkeeping/14dz-the-postgres-redesign-against-own-yardsticks.md) | the Postgres cutover re-read against its own five yardsticks: **two pass** (pending-probe clock 0.1-39ms against 3.2-8.3s; `/similar` 0.03s against 14s idle / 280s loaded), three miss. The re-measure is what found them: the three gated stages still `Seq Scan images` because `idx_pend_caption_*` does not cover `pg.GATE`; **five view functions raised rather than rendering**, so the whole review half of the viewer was a 500 since the cutover; and the ETL's COPY never advanced `images_id_seq`/`groups_id_seq`, so the first `INSERT ... RETURNING id` after it failed. `?q=knight` 12.05s wants a trigram GIN, `scoring()` is 66.2s over 4.97M rows x 20 axes, and the merged `measure` is 1.06x against a 1.08x gate on a confounded baseline |
