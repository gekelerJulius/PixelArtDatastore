# § 14ck. A person rejected 91 of the reject-like top 100 [0.836, 0.958] (2026-09-11)


TODO entry 35's yardstick, read off the answers in `/label?q=rejectlike` with
`notpix.reject_precision`:

| top k | answered | rejected | precision [exact 95%] |
|---|---|---|---|
| 25 | 25 | 21 | 0.84 [0.639, 0.955] |
| 50 | 50 | 43 | 0.86 [0.733, 0.942] |
| 100 | 100 | 91 | **0.91 [0.836, 0.958]** |

**Forty of those hundred were byte copies of the reject beside them** (§ 14cf),
and a reject now takes a file's byte copies anyway (§ 14cj). If all forty are
among the 91 rejected, what the ranking adds is 51 of 60, 0.850 [0.734, 0.929].
The three depths' intervals overlap, so this is no trend with depth. Nothing is
retired automatically, and where precision falls off below rank 100 is
unmeasured: those are simply the next cards in the same deck.
