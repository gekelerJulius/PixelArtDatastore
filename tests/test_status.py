"""The log parser behind `pad status`'s per-stage rate and ETA."""
from pad import status


def _log(tmp_path, lines):
    p = tmp_path / "pipe.log"
    p.write_text("".join(lines))
    return str(p)


def test_recent_rates_and_eta(tmp_path):
    path = _log(tmp_path, [
        "  pending attrs                694047\n",        # header, not a chunk
        "11:50:00  [cpu] idle: 0\n",                       # zero: no rate
        "11:52:00  [gpu] artist-focus: 256\n",
        "11:58:00  [gpu] artist-focus: 256\n",
    ])
    # 12:00:00, so both chunks are inside a 15-minute window: 512 in 900s.
    rates = status.recent_rates(path, 900, now=12 * 3600)
    assert rates == {"artist-focus": 512 * 60 / 900}
    assert status.human(618000 / rates["artist-focus"]) == "13d"


def test_only_the_window_counts(tmp_path):
    path = _log(tmp_path, [
        "11:00:00  [gpu] attrs: 1000\n",                   # an hour ago
        "11:58:00  [gpu] attrs: 300\n",
    ])
    assert status.recent_rates(path, 900, now=12 * 3600) == {"attrs": 300 * 60 / 900}


def test_midnight_rollover(tmp_path):
    """No date in the timestamps, so yesterday's 23:58 is two minutes ago -
    and yesterday's 00:05 must not be counted as five minutes from now."""
    path = _log(tmp_path, [
        "00:05:00  [gpu] attrs: 999\n",
        "23:58:00  [gpu] attrs: 300\n",
    ])
    assert status.recent_rates(path, 900, now=0) == {"attrs": 300 * 60 / 900}


def test_a_stopped_stage_has_no_rate(tmp_path):
    path = _log(tmp_path, ["09:00:00  [gpu] attrs: 300\n"])
    assert status.recent_rates(path, 900, now=12 * 3600) == {}
    assert status.recent_rates("no-such.log") == {}
