# Is the design sound?

previous: [Is composition a prompt problem?](02-is-composition-a-prompt-problem.md) · part of [Plan, compose, paint: the
review before it is built (2026-10-28)](../plan-compose-paint.md) · next: [Alternatives](04-alternatives.md)

**Planner.** It is sound if the plan comes from the same distribution as the captions the composer trained
on, and if it samples rather than taking the mode. Retrieved picks sit at pool8 0.549 against the targets, so
even argmax planning keeps the composition; the open question is whether a text plan can transmit it. The parts:

* **Distribution.** Florence2 and qwen3-vl both captioned 1,060,954 corpus images, and 45,450 of the 51,048
  pool rows have a florence2 caption. So (terse -> dense) pairs exist at scale. A small text LLM fine-tuned on
  them learns p(dense | terse) in the corpus's own words. Prompt engineering alone would write in the LLM's
  words, which is another distribution shift for the composer.
* **Diversity.** Fine-tuned planners mode-collapse too. Sample at temperature 1, and gate on plan diversity:
  a text-embedding two-sample test of planned descriptions against held-out real florence2 captions for the
  same terse prompts, with the real-vs-real floor beside it.
* **Faithfulness.** The plan must not contradict the prompt. Keep the prompt as the first paragraph, and score
  R@1 against it, which bench already does.

**Composer.** The LoRA must learn to read dense captions without losing terse ones. Retrain on the pool with
captions mixed: terse alone, dense alone, and terse + dense in the planner's format. Then one checkpoint serves
both, and terse-only stays a fallback. The pool's captions are already stored, so this costs a LoRA run (about
2 h), not a captioning pass.

**Painter.** Training it on abstract(real) -> real leaves a gap at every level (ladder above). Train it
instead on composer(noise(real, t)) -> real: renoise a pool real to t, let the composer finish it, and pair
that draft with the real. The draft keeps the real's layout and carries the composer's rendering, which is
exactly what the painter sees at test time. The gap is closed by construction, and the painter's job is
rendering only. Two earlier findings bound it:

* A CE-only renderer restates its condition (gate 2, paradigm.md), and no reward on a small renderer reached
  SigLIP's tell (§ 14km). That tell is lost fine detail, which starts at SANA's VAE (§ 14kl). Iris composes at
  full resolution through a different VAE, so the painter's input is not the input that killed gate 2. That
  has to be re-measured on Iris drafts before the painter is built: the recon ceiling, reals -> Iris x0 at
  t -> snapped to the real palette, through siglip_why.
* The palette is the pixel critic's lever (gate 2's 0.526 against 0.657). The painter predicts the palette
  from the draft, and its eval reports the real-palette ceiling beside it.
