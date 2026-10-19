
import io
import urllib.error

import pytest

from pad import util


def _502():
    return urllib.error.HTTPError("http://x", 502, "Bad Gateway", {}, None)


def test_urlopen_retry_survives_a_502(monkeypatch):
    """One 502 is llama-swap loading or restarting a model, not an outage."""
    calls = []
    monkeypatch.setattr(util.time, "sleep", lambda s: calls.append(s))
    answers = [_502(), io.BytesIO(b"ok")]

    def fake(req, timeout=None):
        a = answers.pop(0)
        if isinstance(a, Exception):
            raise a
        return a

    monkeypatch.setattr(util.urllib.request, "urlopen", fake)
    assert util.urlopen_retry("req") == b"ok"
    assert calls == [120]


def test_urlopen_retry_gives_up(monkeypatch):
    """A real outage still raises, so the row stays pending."""
    monkeypatch.setattr(util.time, "sleep", lambda s: None)
    monkeypatch.setattr(util.urllib.request, "urlopen",
                        lambda req, timeout=None: (_ for _ in ()).throw(_502()))
    with pytest.raises(urllib.error.HTTPError):
        util.urlopen_retry("req")


def test_urlopen_retry_does_not_retry_other_errors(monkeypatch):
    """A 400 is an answer; retrying it wastes two minutes to be told again."""
    err = urllib.error.HTTPError("http://x", 400, "Bad Request", {}, None)
    monkeypatch.setattr(util.time, "sleep", lambda s: pytest.fail("slept on a 400"))
    monkeypatch.setattr(util.urllib.request, "urlopen",
                        lambda req, timeout=None: (_ for _ in ()).throw(err))
    with pytest.raises(urllib.error.HTTPError):
        util.urlopen_retry("req")


# Four tests were here and all four were about SQLite's one-writer file lock:
# `commit_retry` survives a locked db and gives up on one, a stale store is
# refused rather than migrated, and the caption spool survives a locked store.
#
# Postgres has readers and writers that do not block each other, so "a locked
# store" is not a state a test can construct. `commit_retry` now absorbs a
# deadlock between two lanes updating the same rows - a ten-line retry loop
# with its ceiling in its own docstring - and `StaleSchema`, `pad migrate`'s
# DDL and the spool are all deleted.


def test_ci_is_the_exact_interval_and_none_without_data():
    assert util.ci(0, 0) == (None, None)
    lo, hi = util.ci(3, 3)
    # Clopper-Pearson at k=n: the lower end is (alpha/2)^(1/n), not Wald's 1.0
    assert type(lo) is float and hi == 1.0 and abs(lo - 0.025 ** (1 / 3)) < 1e-9


def test_boot_draws_the_intervals_already_published():
    """`verify.ci` drew one (n, len) matrix and `pad evals` n rows of
    `integers(0, len, len)`; `util.boot` replaced both and has to give their
    numbers to the last bit, or every cited interval moves."""
    import numpy as np

    from pad import util, verify
    g = np.random.default_rng(3)
    t, f = g.random(57), g.random(57) * 0.8
    rng = np.random.default_rng(0)
    a = [verify.auc(t[i], f[i])[0] for i in rng.integers(57, size=(300, 57))]
    assert verify.ci(t, f, n=300) == tuple(np.percentile(a, [2.5, 97.5]))

    def mae(p, y):
        if len(set(y.tolist())) < 2:
            raise ValueError
        return np.abs(p - y).mean()
    y = (g.random(9) > 0.5).astype(float)
    p = g.random(9)
    rng, got = np.random.default_rng(0), []
    for _ in range(200):
        i = rng.integers(0, 9, 9)
        try:
            got.append(mae(p[i], y[i]))
        except ValueError:
            pass
    assert util.boot(mae, p, y, n=200) == tuple(map(float, np.quantile(got, [0.025, 0.975])))
