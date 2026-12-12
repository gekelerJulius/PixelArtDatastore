# The problem, checked

part of [Detail without a fight: where the Iris LoRA loses it, and losses that agree with
MSE](../detail-without-a-fight.md) · next: [Candidate causes in the sampler, with the published fix for
each](02-candidate-causes-in-the-sampler-with-the-published.md)

The Iris-3B LoRA benches at pixel C2ST 0.61-0.68 and SigLIP 0.57-0.64 on the
matched bench (floors 0.429 / 0.418). Its samples have 65-70% of the reals'
edge density: the gap sits on canvases >= 144 px (fg edge 0.13-0.19 against
0.264, fg runs 4.1 px against 3.5) and in background share (0.32-0.36
against 0.28), with small canvases' foreground close (0.243 against 0.240 on
e15adv). An x0-space detail term (EDGE 0.5 -> 1.5) and an x0-space critic
(e15adv, d_acc 0.508) did not move the samples.

**Why the x0 terms fight MSE (verified).** Flow matching's minimiser is
E[x0 | x_t]. That conditional mean is legitimately flatter than any one real
at high t, and the ODE turns means into samples. A term that grades the
one-step x0 against a real's edge density asks for a different minimiser, so
MSE and the term pull apart by construction. The literature agrees in its
own way: when papers change the loss itself, the optimum moves (Lin & Yang's
self-perceptual loss, CAFM's learned criterion "induces a different
generalized distribution").

**chain-r's ladder (measured, `LADDER=1`, EMA30 weights).** The x0's edge
share minus its real's, on held-out reals noised to t:

| t | 0.5 | 0.3 | 0.2 | 0.1 | 0.05 | 0.02 |
|---|---|---|---|---|---|---|
| gap | -0.029 | -0.011 | -0.0048 | -0.0020 | -0.0018 | -0.0009 |

The gap closes as t -> 0. **Given a real x_t, the network draws the detail.**
Capacity (TODO 164) and low-t weighting (`T_MU`) are not the bottleneck. The
loss happens between the network and the finished sample: in the sampler, or
in the network's inputs during sampling, which are its own x_t and not a
real's.

A caveat on reading t. Iris works at 4x, so one art pixel is a 4x4 block of
i.i.d. noise. The block mean's noise is t/4, which makes the art-pixel SNR 16x
the nominal one. 1-art-pixel detail is therefore decided around t = 0.2-0.5,
not near 0. That is the window where the projected sampler fits its palette
(T_FIT 0.5) and freezes it (T_FREEZE 0.2), and where guidance acts. It also
means `T_MU < 0` would move training steps to where the ladder says nothing
is left to learn. Dropped.
