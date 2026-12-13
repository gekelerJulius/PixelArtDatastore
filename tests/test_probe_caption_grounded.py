import json
import sys
from pathlib import Path

from pad import attrs, util

sys.path.insert(0, str(Path(__file__).parent.parent / "probes"))


def sent(monkeypatch, *a, **k):
    got = {}

    def fake(req):
        got.update(json.loads(req.data))
        return json.dumps({"choices": [{"message": {"content": "x"}}]}).encode()
    monkeypatch.setattr(util, "urlopen_retry", fake)
    attrs.ask(*a, schema=None, **k)
    return got


def test_ask_takes_a_second_turn_and_leaves_one_prompt_alone(monkeypatch):
    # content parts are a list too: only a list of messages is sent as it is
    parts = [{"type": "text", "text": "what"}]
    assert sent(monkeypatch, parts)["messages"] == [{"role": "user", "content": parts}]
    turns = [{"role": "user", "content": parts}, {"role": "assistant", "content": "a cat"},
             {"role": "user", "content": "look again"}]
    assert sent(monkeypatch, turns)["messages"] == turns


def test_thinking_is_off_unless_asked(monkeypatch):
    # on by default it spends the whole budget and returns "" with no error
    off, on = sent(monkeypatch, "p"), sent(monkeypatch, "p", think=True)
    assert off["chat_template_kwargs"] == {"enable_thinking": False} and off["reasoning_effort"] == "none"
    assert on["chat_template_kwargs"] == {"enable_thinking": True} and "reasoning_effort" not in on


def test_a_verify_arm_edits_an_arm_that_exists():
    import caption_grounded as g
    for name, (base, _) in {**g.ARMS, **g.VERIFY}.items():
        assert base is None or base in g.ARMS, name
