# What a 10-minute budget per image changes, and what it does not (2026-10-26)

The owner's requirement (2026-10-26): generation time does not matter up to **10 minutes per image on this
machine**. The student stays the main line until every option for it is exhausted, because it trains far faster
and fits bigger batches, so it is where we find out what works. Pure distillation from Iris cannot pass Iris, and
Iris is not at the goal either.

**Sharpened the same day:** 10 minutes is the hard cap, not the target. **The ideal is about 1 minute or less per
image**, and fast training that reaches good quality matters most. Every extra cost on the draw has to earn a
measured gain, and the deploy setting is the cheapest one on the flat part of each curve. That leaves about 10x of
headroom over today's 5-6 s draw to spend, not 100x.

This section is a research pass over what that requirement opens up. Every paper below was read from
`papers/pdf/` (index: `papers/README.md`, cited in: time-budget.md).

One file per section:

1. [The headroom](time-budget/01-the-headroom.md)
2. [What the budget does not change](time-budget/02-what-the-budget-does-not-change.md)
3. [What it changes](time-budget/03-what-it-changes.md)
4. [The order on the student](time-budget/04-the-order-on-the-student.md)
5. [§ A measured on w3 (2026-10-26)](time-budget/05-a-measured-on-w3-2026-10-26.md)
6. [The gate before Iris KD (2026-10-26): passed, and by a wide
   margin](time-budget/06-the-gate-before-iris-kd-2026-10-26-passed-and-by-a.md)
7. [Iris KD as a high-t expert (2026-10-26): Iris adds a little, and the expert costs as
   much](time-budget/07-iris-kd-as-a-high-t-expert-2026-10-26-iris-adds-a.md)
8. [DDO round 1 trained, bench deferred; where the separation lives
   (2026-10-26)](time-budget/08-ddo-round-1-trained-bench-deferred-where-the-separ.md)
9. [The student's text encoder carries half of Iris's caption information
   (2026-10-27)](time-budget/09-the-student-s-text-encoder-carries-half-of-iris-s.md)
10. [The gradient noise scale (2026-10-27): the layout is learned at 1% signal per
    step](time-budget/10-the-gradient-noise-scale-2026-10-27-the-layout-is.md)
11. [A pretrained layout stage: SANA-0.6B untuned, finished by w3
    (2026-10-27)](time-budget/11-a-pretrained-layout-stage-sana-0-6b-untuned-finish.md)
