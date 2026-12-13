import torch
from iris3b.nn.embeddings import PixelEmbedder

from probes.iris_common import Last


def test_last_keeps_one_position_table_and_the_same_output():
    e = PixelEmbedder(3, 8, 2)
    ref = [e(torch.ones(1, 3, s, s)) for s in (4, 6, 4)]
    assert len(e._pos_cache) == 2
    e._pos_cache = Last()
    got = [e(torch.ones(1, 3, s, s)) for s in (4, 6, 4)]
    assert len(e._pos_cache) == 1 and all(torch.equal(a, b) for a, b in zip(ref, got))
