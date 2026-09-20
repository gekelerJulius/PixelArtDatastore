# § 14cj. A copy is proved on the original file: 115,721 retired, and the 161 the cleaner made equal stay (2026-09-11)


**Narrows § 14ci's rule.** `pix_sha` hashes the pixels `clean` wrote, not the
file that was scraped. `probes/copy_proof.py` decoded both original files for
every image that equal `pix_sha` alone called a copy, with the pipeline up:

| copies by § 14ci's rule | 115,883 |
|---|---|
| equal `sha256` | 113,707 |
| equal `pix_sha`, different bytes | 2,176 |
| ... originals decode to equal RGBA | **2,015** |
| ... originals differ in pixels | 93 |
| ... originals differ in size | 68 |

`dupes.dedupe` now treats equal `sha256` as proof and equal `pix_sha` only as
a proposal: it decodes both originals before it retires anything
(`dupes.same_pixels`). Retiring every copy that is proved this way was Juli's
decision.

**The veto first** (entry 16's step 1). `pad dupes --veto` ran the moment
`embed-image` drained, at 15:39. It re-scored 147,912 edges on today's vectors
and proposed 18,946 live pairs. **Then `pad dupes --dedupe --apply`** ran with
the pipeline up and retired **115,721** in about four minutes.

| `probes/dupes_last.py --total` | suspects | images |
|---|---|---|
| before the veto (15:28) | 149,621 | 1,349,936 |
| after the veto (job log) | 96,974 | |
| after `--apply` (15:47) | **96,084** | **1,234,215** |

The veto spared 52,647 of 149,621 suspects, **0.352**. That is inside § 14bz's
0.400 [0.293, 0.515], but § 14bz measured only the `moved` class, so this is a
consistency check, not a replication. Afterwards the old rule finds 159 copies
and the originals differ for every one of them. `rejects` holds 627,273 rows,
384,008 of them copies.

**A person's reject now takes its bytes with it.** § 14cf found 40 byte copies
of manual rejects among the reject-like top 100. `ingest.retire_copies`
retires every live row with the rejected file's `sha256`, and
`restore(copies=True)` brings the same set back, which is what the deck's undo
calls. The 11 live byte copies of 746 manual rejects were retired with
`pad reject`, and 0 are left against 757.
