# § 14y. Entry 22 landed: `emb_image` is one encoder now (2026-09-05)


The re-embed ran `./gpu-job.sh reembed` from 14:37 to 18:29 - **3h52m against
the 3h49m § 14v predicted** - and `align --redo` behind it rescored all
845,414 rows by 19:12, leaving 5,663 below `GATE` 0.109. `emb_image` held its
row count throughout: `store(replace=True)` overwrites in place, so no stage
that reads the table was ever blind (§ 14w).

**The yardstick is § 14l's identical-pixel table, re-read on the same query:**

| stored cos | before | after |
|---|---|---|
| >= 0.999 | 3,600 (90.0%) | **4,000 (100.0%)** |
| 0.99 - 0.999 | 0 | 0 |
| 0.90 - 0.99 | 71 (1.8%) | 0 |
| < 0.90 | 329 (8.2%) | 0 |

p05 **1.0000**, p50 1.0000, min **1.0000**, against p05 0.8874 and min 0.7349
before. That is what `emb_naflex` already measured (4,000 of 4,000) and what a
single-encoder table has to give. The 10% of exact copies that could not
recognise themselves are gone, and `dupes`, `notpix`, `outliers`,
`groups.sheetness`, `align`, `neighbours` and `pad search` are reading one
encoder for the first time.

**What this unblocks and what it invalidates.** Entry 26 (the neighbour vote)
was blocked on exactly this and is now the cheapest unbuilt feature on the
list. Anything read off a k-NN over `emb_image` *before* today was read off the
mixture - § 14m's per-source AUCs and the entry-1 fine-tune's gains are floors,
as § 14l already said, and the duplicate distributions in § 13 were measured
across it. That includes this file's own tag-verification column: § 14p and
§ 14x's `cosine` scorer reads the stored vectors, so the 0.6120 there and the
0.7266 ensemble fitted over it are both pre-re-embed. Re-running
`pad verify --ensemble --set tags -n 1000 --seed 0` is minutes on the E-cores
and is owed before entry 26 is scored against it.

**One operational note, because it cost half an hour.** `reembed-pass.sh`'s
`align --redo` died on `db.StaleSchema` - the DDL had moved while the pass ran
- and the message it printed named a command argparse rejects (`pad migrate
--db ...`, fixed in 7ddbe90 to `pad --db ... migrate`). A long detached pass
should be started from the same commit it will finish on.
