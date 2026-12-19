# § 14ds. 174 GB of a full disk was rejections' bytes, not their rows (2026-09-16)


The nvme was at **91% (339 GB free of 3.6 TB)** with the four-lane scrape
landing 10k/min, so the question was which of the store's 3.1 TB is held by
something already judged. Measured over 1,465,805 `rejects` rows and
4,669,872 `derived/` files, by `os.path.getsize` per path:

| What | Files | On disk |
|---|---|---|
| deterministic rejections (duplicate 58.9, source 19.9, blank 6.6, unsplit/too small/placeholder/unreadable/npy 0.3) | 722,529 | **85.9 GB** |
| review rejections (medium 39.4, reject_suspect 2.4, manual_review 0.8) | 743,276 | **44.0 GB** |
| `derived/*.png` no live `clean_path` names | 2,435,466 | **42.3 GB** |
| `rejects.meta` json over the deterministic tier | 599,985 rows | 2.0 GB |

Two things are worth reading off that table. **The tiers are inverted from
what they cost.** 527k `reject_suspect` rows are 2.4 GB and 16k `medium:` rows
are 39.4 GB - the classifier's tier is sheet cells at 24x24, and the medium
gate's is 1080p screenshots off r/IndieDev. A row count is not a disk figure.
And **52% of `derived/` was garbage**: `retire` deletes the images row and
`clean.py` names its output by that id, so every retirement since the cleaner
landed leaked a PNG that nothing can ever open again.

**Nothing here is a row.** What makes a rejection reversible is the `rejects`
row - `source`, `sha256`, `meta` - the url inside `meta` (87-100% of rows carry
`meta.url` or `meta.page`), and, for anything retired after § 14co's fix, the
SigLIP2 vector `ingest.retire` copies into `emb_retired` (**753,681 vectors**,
3.4 GB, the reject classifier's whole positive class). The file is the one part
of that which is re-fetchable, so the file is the part `pad purge` unlinks.
`derived/` is not even that - it is one `clean` re-run, ~0.1s.

A purged path also needs no special case in `restore`: `features.extract`
fails on the missing file and `add` writes it straight back to `rejects` as
`unreadable:`, so it never becomes an images row pointing at nothing. The
missing half is re-downloading from `meta.url` first, and it is not written
until someone actually needs to restore one.

`rejects` was **6.9 GB of the 39 GB database** - second only to the two vector
tables (10.7 and 7.3) and larger than `images` (3.5). Most of it is one
opengameart `description`/`tags` blob repeated once per file in the zip;
keeping only what finds the file again (url, page, post_id, title, author, id,
license) is 2.0 GB of json over 599,985 rows, returned by the VACUUM.

Backups moved to the external disk in the same pass: 8 daily snapshots were
**68 GB** beside the file they back up, which is not a backup of the device.
Now every other day, cap 32 GB, 4 snapshots, on `/media/juli/Extern` - with a
mount check, because the failure mode of a missing external is a directory
created on `/` and 7 GB written into it nightly, silently.

The VACUUM that returns the freed pages is **22 minutes** on this file
(38.2 GB -> 32.5 GB) and writes the whole rewrite through the WAL first, so it
wants the database's size again in free space and leaves a 35 GB WAL that only
`wal_checkpoint(TRUNCATE)` gives back - the pipeline has to be stopped for both.

**Result: 339 GB free -> 633 GB.** Repro:

```bash
env -u PYTHONPATH .venv/bin/python -m pad purge --tier deterministic review --derived --meta
```

### Second pass, 2026-09-22: 1,198.8 GB

Run after entry 77's head77 retire (§ 14en), with the store on Postgres and
the corpus at 6.16M rows, as `--tier deterministic review --derived --apply`:
**659,087** deterministic files (487.9 GB), **2,170,451** review files
(710.5 GB), **81,383** orphaned derived files (0.5 GB). `df` moved 291 GB free
-> 1.4 TB (92% -> 60%); it counts ~0.1 TB less than purge does because
`--link`ed originals share an inode and unlinking one name frees nothing while
a live name still holds it. The whole pass took minutes, not hours.
