## 14gb. A title's credit names the maker 79% of the time, so no name is written from one

`pad authors --titles` (`author.titles`, `author.credits`), entry 109 part 3a,
2026-10-02. The owner's bar for writing the credited name as an `author`
claim: a 95% lower bound of precision >= 0.95 on 300 hand-read titles.

**The pass.** 29,303 distinct (uploader, title) pairs matched the flag regex
and were read by `qwen3-vl` through `attrs.ask`, text only: about 4 titles/s
with the card at 90% and 189 W of its 200 W cap, pipeline stopped. A 300-title
run came first and gave the same rate.

**The read.** `probes/author_title.py sample` draws 300 distinct titles whose
answer is "other" with a name that is written in the title and is not the
uploader's handle - the set `--names` would write. Read by hand (the lists are
in the probe):

| | of 300 | 95% interval |
|---|---|---|
| the name is who made the image | 238, **0.793** | [0.743, 0.838] |
| "uploader is not the artist" is true | 239, 0.797 | [0.747, 0.841] |
| the same, if `Smooth-Row-4744` is Douglas Silva | 214, 0.713 | [0.659, 0.764] |

The upper end, 0.838, is 0.11 under the bar: **no name is written**, and
`--names` stays off. The 62 wrong names are not noise a better prompt removes:
a palette, shader, tutorial or character credit (26), the musician of a
song-titled piece, the painter of a recreated painting, "our team", "AI", and
`by` in a sentence. The model reads each as it is written; the title does not
say the thing the claim needs.

**The flag is worse than it was booked as.** The owner's fallback was to write
only `uploader_is_artist = no`. On the same sample that flag is false on 61
titles, because the uploader did draw it - 13 say so ("By me: (NeophiteByte)",
"I drew these, ideas by u/x"), 7 name the uploader's own handle respelled
(`EmaDAart` from `Emadart`), and 41 credit something other than the drawing.
One account posts 25 of the 300 as "By Douglas Silva" and is very likely him,
which is the third row. `credits` now skips a title with "by me" or "I
drew/made", which took **392 of 11,740 rows** back (11,348 flagged, 4,315
live). The rest stands: a flagged row loses its author and is unknown, which
costs a label; an unflagged repost keeps a wrong one, which costs every
yardstick that reads it. At 0.71-0.80 true that trade still favours the flag,
but it is the owner's call and it is one `DELETE ... WHERE source = 'title'`
and a `pad authors` to undo.

The sample is of answers *with* a name; an "other" answer with no name
("artist unknown", "not mine") is flagged too and was not read.
