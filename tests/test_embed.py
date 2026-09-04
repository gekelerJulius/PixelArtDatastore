"""The text tower's batching. Offline: the model and tokenizer are stubbed."""
import numpy as np

from pad import embed


class _Batch(dict):
    """What a tokenizer returns: a mapping that can move to a device."""

    def __init__(self, ids):
        super().__init__(ids=ids)

    def to(self, device):
        return self


def test_query_text_chunks_and_keeps_order(monkeypatch):
    """A caller may hand in thousands of phrases; one forward per TEXT_BATCH."""
    sizes = []

    class Fake:
        def get_text_features(self, ids=None):
            sizes.append(len(ids))
            # one row per string, carrying its own index: order is checkable
            return np.array([[float(i), 1.0] for i in ids], np.float32)

    monkeypatch.setattr(embed, "_load", lambda name: (Fake(), None))
    monkeypatch.setattr(embed, "_text_tokenizer",
                        lambda name: lambda ss, **kw: _Batch([int(s) for s in ss]))
    monkeypatch.setattr(embed, "_norm", lambda x: x)
    monkeypatch.setattr(embed, "TEXT_BATCH", 4)

    out = embed.query_text([str(i) for i in range(10)])
    assert sizes == [4, 4, 2]
    assert [r[0] for r in out] == list(range(10))
    assert embed.query_text([]).shape == (0, 0)
