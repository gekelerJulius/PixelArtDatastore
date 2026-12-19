# Plan, compose, paint: the review before it is built (2026-10-28)

The owner proposed an LLM that turns a terse prompt into a dense description (content, layout, tone), with a
generator trained to follow it and a detail stage trained on our data. The design that came out of that:

1. **Plan.** A text model expands the user's prompt into a dense description in the corpus's own caption
   distribution.
2. **Compose.** Iris, with a LoRA that has seen dense captions, draws the scene. It owns the layout and tone.
3. **Paint.** A native palette-index painter, trained on reals, redraws every pixel from the composer's draft.
   It owns the palette, the grid, dithering and fine detail.

This page checks that design against the data before the expensive parts are built. It covers whether the
theory holds, what the alternatives are, what the implementation checks found, and what each experiment's
likely outcomes mean for the next step.

One file per section:

1. [Why the split](plan-compose-paint/01-why-the-split.md)
2. [Is composition a prompt problem?](plan-compose-paint/02-is-composition-a-prompt-problem.md)
3. [Is the design sound?](plan-compose-paint/03-is-the-design-sound.md)
4. [Alternatives](plan-compose-paint/04-alternatives.md)
5. [Implementation checks](plan-compose-paint/05-implementation-checks.md)
6. [What each result means](plan-compose-paint/06-what-each-result-means.md)
