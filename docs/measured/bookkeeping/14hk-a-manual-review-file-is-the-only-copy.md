# § 14hk. A manual_review file is the only copy: 13.5% of its urls serve their own bytes (2026-10-09)

TODO entry 65. The question: if a person restores a `manual_review` reject,
does its `meta.url` still serve the file? The entry's gate: under ~50% and the
entry closes in favour of never purging that tier. **It closed at 13.5%.**

**The tier** (2026-10-09): **212,922** rows, **200,618 (94.2%) already have no
file**; 159,692 (75.0%) carry a url or a page. Of the files, sheet cells
170,030 are **100% purged** and harvested files 42,237 are 70.9% purged
(87.8% of them with a pointer).

**The sample** — 200 rows, `ORDER BY md5(id::text)` over `state <> 'live' AND
reason LIKE 'manual_review%'`, each row's `seen` landing url tried first, then
`meta.url` / `meta.page`, bytes hashed against the row's `sha256`:

- **27/200 = 0.135 [0.091, 0.190]** have a url that serves the row's own bytes.
- 121/200 = 0.605 [0.534, 0.673] answered with bytes that are *not* the file.
- 50/200 carry neither a url nor a page.
- 2/200 = 0.010 [0.001, 0.036] got no answer at all (6 individual requests
  answered 403; no 404s, no timeouts).

**Why the url is not the backup it looks like.** Every one of the tier's
145,451 urls is an `opengameart.org/content/<slug>` post page, never a file
url; the spriters/pixilart/reddit rows carry `meta.page` with no url at all.
**80% of the tier is a sheet cell** (`sheets/<post>_<row>_<col>.png`) cut by
the cutter deleted in b36f521, and `purge.refetch` already records that a
re-cut is not byte-identical — following the page to its image links reaches
the sheet, never the cell: **0/157 [0.000, 0.023]**. The reachable half is the
harvested file, named `<sha1(url)>.<ext>`: **27/43 = 0.628 [0.467, 0.770]**,
reached 16 times through `seen`'s landing url and 11 through a page's image
link. That route already exists as `purge.refetch`, so a restore branch adds
nothing for the 80% that is unrecoverable.

**The rule wired.** `manual_review` is out of `purge.REVIEW`, so
`pad purge --tier review` never unlinks its file: a purge there is not
reversible for four fifths of the tier. `tests/test_purge.py` pins it
(`test_files_never_purge_manual_review`), and the LABELLED guard moved to
`reject_suspect`, the half of the review tier that *is* purgable.

Script: `probes/purge_restore.py` (2,892s for 200 rows, sequential one worker,
`scrape.get`'s per-host throttle pacing it; read-only — no row, file, temp
table, or DDL).
