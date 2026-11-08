"""Efficient adjoint matching (arXiv 2605.11480, github.com/swswss/EAM train_eam.py): the closed-form regression target
that tilts the LoRA's distribution by exp(lam * r). todo/186 has the plan and which of their settings carry over."""


def target(v_base, x1, eps, t, grad_r, lam, c=1.0, eps_scale=0.0, coeff="tilt", coeff_max=100.0, self_v=None):
    """The velocity target at x_t = (1 - t) x1 + t eps and the per-sample loss weight, in Iris's convention (t = 1 noise,
    v = eps - x). EAM's code writes it with s = 1 - t; the base / self / eps coefficients are its lines 476-503, in fp64
    with s clamped at 0.02 as there.

    COEFF is the reward term's. "code" is their (1-s)^0.9 / s^1.5 <= 100, which the paper calls a stability rescale:
    on tests/test_gen_eam.py's Gaussian it has no fixed point, and the drawn mean walks past the tilt to 25x it in 2,000
    rounds and is still climbing - reward ascent stopped by the step count, which a density-ratio reward over-optimises.
    The paper's exact (1-s)/s exp(int D) is stable but lands 3x past, because eq. 21's reused x_t biases the other
    terms. "tilt" is the coefficient whose fixed point under those same terms is the tilt on an isotropic Gaussian,
    (2c-1) s^2 (1-s) / (D Q): within 0.05 of lam S w on an anisotropic one too, so lam = 1 means "match the data".

    SELF_V, the policy's own detached velocity at x_t, stands in for (eps - x1), which is its expectation given x_t on
    the policy's own draws: same mean target, without the per-pair noise. On Iris that noise was 3,800x the reward
    term's mean, 14.7M samples a step to see the reward (probes/eam_snr.py). Where x1 is projected the two differ by
    the projection, so the stand-in also drops the pull to learn it, which the sampler applies anyway."""
    s = (1 - t.double()).view(-1, *[1] * (x1.dim() - 1))
    d = 2 * c * s**2 - 2 * s + 1
    sd = s.clamp(min=0.02)
    if coeff == "code":
        k = ((1 - s)**0.9 / sd**1.5).clamp(max=coeff_max)
    else:
        k = (2 * c - 1) * s**2 * (1 - s) / (d * (s**2 + (1 - s)**2))
    f = lambda a: a.to(x1.dtype)  # noqa: E731
    tgt = (f((2 * c - 1) * s**2 / d) * v_base + f((1 - s)**2 / d) * (eps - x1 if self_v is None else self_v)
           - eps_scale * f((2 * c - 1) * s * (1 - s) / d) * eps - f(k) * lam * grad_r)
    return tgt, f(sd**1.5 / ((1 - s)**0.9 + 1e-8)).view(-1)
