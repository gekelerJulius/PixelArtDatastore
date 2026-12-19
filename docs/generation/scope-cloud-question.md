# Scope, and the cloud question


**v1 is entirely local.** A klein-4B LoRA trains on the 4070; the sprite model is
sized to.

Be honest about capacity afterwards: a LoRA is a small adapter and this is a
multi-million-image domain shift (5.86M gated rows, 2026-10-19), which is closer to a full finetune's job. So the
sequence is — train locally, measure, and only if the bench says *adapter
capacity* is the binding constraint (rather than data selection or caption
quality) does a few hundred dollars of rented H100 for one full 4B finetune pass
become justified.

Let the measurement decide, the same way `pad/bench.py` already overrules
`docs/measured/README.md`.
