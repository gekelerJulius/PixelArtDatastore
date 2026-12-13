# Keeping the learnings (part of the weakness review)

There are two files, and the split keeps the one every generator agent reads short:
- `docs/generation/learnings.md` is the index every generator agent reads: **one line per rule**, its number and
  its claim, under a heading per part. Keep it under about 100 lines.
- `docs/generation/learnings/1-measuring.md` to `5-critics.md` hold each rule in full: the claim, the numbers behind
  it, and a short link to where it was measured, in a few lines. A rule that needs a paragraph is two rules, or
  detail that belongs in the source. Add a rule to both files. Numbers are stable, because other docs cite them: a
  new rule takes the next free number, and a merged rule keeps one number and adds the absorbed ones to the index's
  mapping line.
- `docs/generation/learnings/by-day.md` indexes **the evidence**: parts in `learnings/by-day/`, one line per finding
  under `### <date>: <topic> (<links>)`, new lines in the last part. When that part nears 300 lines, start the next
  part and add its line to the index.

## Read (step 0)

Read the rules and the last three days of the last `by-day/` part. Before you list a suspicion, check it against them:
- **already settled**: cite the rule instead of re-proposing it, unless new evidence changes its premise. Name that
  evidence.
- **an instance of a rule**: say which one. A recurring rule is a stronger finding than a new guess. For example, an
  "ignored condition" is checked for a pairing bug first (rule 7).

## Write (step 4, and after any result that changes the picture)

A finding goes into `by-day.md` only if it passes all of these:
1. **A number backs it**: a measurement, a probe output or a log line. A plan or an expectation is not a learning.
2. **It is general**: it says what to do, or not do, next time, beyond the run it came from. "L2 v2 reads FD32
   16.75" is a result. "Compare at equal T, because T alone moves FD32 by about 3" is a learning.
3. **It is bounded**: a null states its bound and what the bound is a fraction of (CLAUDE.md). A gain is beyond the
   three-seed noise.
4. **It links its source**: the doc section, probe, todo entry or log, as a short relative link.

Then decide what it does to the rules file:
- **It sharpens an existing rule**: swap in the better number or the second example. Do not add a line.
- **It contradicts a rule**: correct the rule in place, and say in `by-day.md` what overturned it.
- **It turns up again on a second day, or changes what the next run should do**: add it as a new rule, in the
  section it belongs to (measuring, diagnosing, designing, sampling, critics and rewards).
- **Otherwise** it stays in `by-day.md` only.

To backfill a day, read that day's write-up (the bold claims, the "Result" and step-back headings, and the TODO
entries' result lines), then filter them through the four tests above.
