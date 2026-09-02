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
