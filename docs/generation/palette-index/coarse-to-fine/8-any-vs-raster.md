# Coarse to fine, part 8: ANY against raster (2026-11-15 afternoon)

previous: [Review of L2, and the samplers (2026-11-15 morning)](7-l2-review-and-samplers.md) ·
[index](../coarse-to-fine.md)

Read the part you need; one file per part:

1. [Does ANY's training match its samplers? (owner, 2026-11-15
   10:05)](8-any-vs-raster/01-does-any-s-training-match-its-samplers-owner-2026.md)
2. [Raster at T 1.0, the copy-only rows, and queue50
   (15:15)](8-any-vs-raster/02-raster-at-t-1-0-the-copy-only-rows-and-queue50-15.md)
3. [T 0.9 closes the curve, and L4 conditions on the crop's nouns
   (20:30)](8-any-vs-raster/03-t-0-9-closes-the-curve-and-l4-conditions-on-the-crop-s-nouns-20-30.md)
4. [Review: L4 reads context but cannot plan objects, and the PLAN gate
   (night)](8-any-vs-raster/04-review-l4-cannot-plan-objects.md)
5. [The pixel model's fixes, and a biased sampler (2026-11-16)](8-any-vs-raster/05-pixel-model-fixes.md)
6. [The 64 px stage (2026-11-16, night)](8-any-vs-raster/06-the-64-px-stage.md)
7. [Not the data, not the plan: exposure bias (2026-11-17)](8-any-vs-raster/07-exposure-bias.md)
8. [What the pixel head sees (2026-11-18)](8-any-vs-raster/08-the-head-s-view.md)
9. [A pixel model that sees four sides (2026-11-18, evening)](8-any-vs-raster/09-four-sided-pixels.md)
10. [The MDM part by part, and its deploy needs](8-any-vs-raster/10-mdm-architecture-and-deploy.md)
11. [Why the MDM stalls: diagnosis plan and first readings](8-any-vs-raster/11-stall-diagnosis.md)
12. [The edge-then-colour model: state, weaknesses and options](8-any-vs-raster/12-model-state-and-options.md)
13. [Draw steps and link logic: what the sweeps showed](8-any-vs-raster/13-draw-steps-and-link-logic.md)
14. [A to 720 minutes, seed noise and what the critics still see](8-any-vs-raster/14-a-to-720-and-the-tells.md)
15. [A to 840, draw order, the real-links oracle and the region fork
   (2026-11-20)](8-any-vs-raster/15-a-to-840-draw-order-and-the-oracle.md)
16. [Region fill as part of B, and how B should handle dither](8-any-vs-raster/16-region-b-and-dither.md)
17. [The link ladder: when in the draw does A go wrong?](8-any-vs-raster/17-the-link-ladder.md)
18. [The plan read, and a scene prior conditioned on the
   caption](8-any-vs-raster/18-the-plan-read-and-the-scene-prior.md)
19. [The prior's palette, plan cooling, A's region count, and where the image tell
    is](8-any-vs-raster/19-prior-palette-plan-cooling-and-a-s-regions.md)
20. [Where each model is used off the task it was trained on](8-any-vs-raster/20-train-deploy-audit.md)
21. [A's carried soft map: memory between draw steps](8-any-vs-raster/21-a-s-carried-soft-map.md)
22. [A drifts on its own draws](8-any-vs-raster/22-a-drifts-on-its-own-draws.md)
23. [Width, then revision in place](8-any-vs-raster/23-width-and-revision.md)
24. [Detail, belief and the prior's share](8-any-vs-raster/24-detail-and-belief.md)
25. [An autoregressive scene prior, two stages, and the chain read's
    noise](8-any-vs-raster/25-an-autoregressive-prior.md)
26. [Where A's gap is: not B, not the step count](8-any-vs-raster/26-where-a-s-gap-is.md)
27. [Every adversarial attempt, and what carries to A and B](8-any-vs-raster/27-adversarial-attempts-reviewed.md)
28. [pick2: which critic's verdict picks better draws](8-any-vs-raster/28-which-critic-ranks.md)
29. [A step back on A: what it is, what is spent, and what is left](8-any-vs-raster/29-options-for-a.md)
30. [Best-of-k on partial redraws, the turn gap, and B's rare colours](8-any-vs-raster/30-best-of-k-and-b-s-colours.md)
31. [An autoregressive A over per-pixel link tokens (option 6)](8-any-vs-raster/31-an-autoregressive-a.md)
32. [What the carried map does: an iterative solver whose answer the first commits fix
    (2026-12-06)](8-any-vs-raster/32-what-the-carried-map-does.md)
33. [On-policy reads, local revision, and a coarse code that commits
    (2026-12-08)](8-any-vs-raster/33-on-policy-reads-and-the-coarse-code.md)
34. [B cooled, merge back on, and the sampler re-swept
    (2026-12-09)](8-any-vs-raster/34-b-cooled-and-the-sampler-resweep.md)
35. [Caption guidance on the scene prior, and identity read by retrieval
    (2026-12-10)](8-any-vs-raster/35-caption-guidance-on-the-prior.md)
36. [One model, end to end: the design (2026-12-10)](8-any-vs-raster/36-one-model-end-to-end.md)
37. [The basics: task, data, model and loss, from deploy back
    (2026-12-10)](8-any-vs-raster/37-the-basics-task-data-model-loss.md)
38. [One3's draws: the sampler, and where a draw fails
    (2026-12-11)](8-any-vs-raster/38-one3-draws-and-its-start.md)
39. [The plan pyramid: one3_pyr, its draws and its speed
    (2026-12-11)](8-any-vs-raster/39-the-plan-pyramid.md)
40. [Commitment, noise and what the coarse code carries
    (2026-12-12)](8-any-vs-raster/40-commitment-noise-and-the-coarse-code.md)
41. [Captions, the carried map, and the move to Colab
    (2026-12-12)](8-any-vs-raster/41-captions-and-the-carried-map.md)
42. [What could still stop one3_pyr13 following its caption
    (review, 2026-12-16)](8-any-vs-raster/42-what-could-still-stop-pyr13.md)
43. [The pixel commit rule: steps, an entropy budget, and how much parallel commits depend
    (2026-12-17)](8-any-vs-raster/43-the-pixel-commit-rule.md)
