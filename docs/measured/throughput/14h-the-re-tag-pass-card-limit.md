# § 14h. The re-tag pass: the card was the limit, the commit cadence was not (2026-09-04)


Entry 18's re-tag is 845,423 rows - the 694,666 the R/B swap reached plus the
150,757 the scraper has added since - so it was worth 80 seconds of card to ask
where its time goes before spending four hours of it.

`nvidia-smi dmon` across a 2,000-image run says the forward is genuinely the
cost: **sm 100%, 190-198 W of a 200 W cap** for the whole steady state, which
is the check § 14f and § 14g exist to demand. Two knobs were tried against it
and both are noise, which confirms the comments already in `caption.tagger`:

| change | img/s |
|---|---|
| baseline (`batch_commit=20`, 3 prep workers, 4 decode workers) | 52.5 |
| commit every 500 rows instead of every 20 | **55.0** |
| ...and 6 prep workers | 54.6 |
| ...and 8 decode workers | 54.5 |

So preprocessing really does feed the stage faster than it eats (§ 14e), and
the only waste was **the spool write plus `drain()` running 2.5 times a second
on the thread the GPU waits on** - the same mistake as decode-on-the-wait-thread,
in a stage that had already fixed the decode version of it. Worth 4.8%, which
is ~12 minutes of the re-tag.

The fix is not a bigger number: 20 rows is 0.36s of wd-tagger and 100s of
joycaption, so a row count cannot be right for both. `caption.COMMIT_EVERY` is
10 seconds, and a crash now costs the same ten seconds whatever the backend was.

The 55.0 is below the 58 img/s in `tagger`'s comment because that one was a
bench with no store behind it. 845,423 at 55.0 is **4.3 hours**, not 3.3.

The live pass agrees with the bench, which is the point of quoting both: 30,200
rows in the first 572 seconds, of which ~40 are the model load and the one-off
`torch.compile`, is **56.8 img/s** steady, at 195 W and 100% sm. So the four
hours are the forward pass and nothing else, and there is no second thing to
find here.

### Entry 21's two fixes were one fix, and it is the context

`qwen-daily`'s prompt cache never hits, and `--cache-ram` was the wrong suspect:
it is already at llama.cpp's 8192 MiB default. **A prompt cache entry is sized
by the slot context, not by the prompt.** At `-c 131072` a ~1500-token request
writes a **204 MiB** entry, so 8 GiB holds ~40 of them and every request evicts
the oldest - 155 evictions in one run of the log, and each one reprocesses all
1333 tokens at **341 tok/s** though its first ~600 are invariant.

`-c 16384` is 8.6x the largest prompt ever measured on that endpoint (p50 281,
p99 1643, max 1896 over 20,000 releases) and shrinks the entry ~8x. Config
edited and llama-swap reloaded; the `print_timing` line that scores it needs the
card, which entry 18 has, so the before/after is owed.

The general form is the one § 14f already stated and this is the third instance:
**a context set far above the workload is not free headroom.** It cost the
vision endpoint its cache through eviction size, and it costs this one the same
way for a different mechanism.
