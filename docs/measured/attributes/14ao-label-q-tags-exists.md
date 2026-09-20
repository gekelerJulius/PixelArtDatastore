# § 14ao. `/label?q=tags` exists (2026-09-07)


Entry 29's queue, and it is four small edits rather than a new view: the chips,
the `tag:<t>` verdict rows and the undo path all predate it. The queue is the
same § 2c hash draw as every other deck here, with the subject ruler's
three-caption requirement dropped - that requirement is about captions and the
tags question is not - so its verdicts pool with the 450 that arrived as a side
effect of entry 14's labelling.

**"Has a tag left to judge" is a scalar per row, not a split-and-compare.**
There is no table of tags; the chips have always split wd-tagger's one comma
list. `length(x) - length(replace(x, ',', '')) + 1` over `trim(text, ' ,')`
against the count of `tag:%` verdicts is the whole predicate. The `trim` is
load-bearing: a trailing comma counts one tag more than the client renders
chips for, and such a row is served forever, shows no card, and never leaves -
the immortal-row shape the scheduler rules are about, arriving in a queue.

`label_save` gets the same predicate asked of one row, because the caption-based
`done` is false for every card this deck writes and the 400-id cache would
otherwise never see the list run short.
