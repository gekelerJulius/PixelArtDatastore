"""probes/prefix_viewpoint.py's one decision: which claims clear the bar.

Offline. The bar is a lower bound, so a perfect run of 19 is not a field and
a point estimate over 0.85 is not a pass.
"""
from probes import prefix_viewpoint as pv


def test_clears_reads_the_lower_bound_not_the_rate():
    assert pv.clears([1] * 19) == 0                 # under MIN_K
    assert pv.clears([1] * 40) == 40
    assert pv.clears([1] * 20) == 0                 # 20/20 is lb 0.832
    assert pv.clears([1, 1, 1, 1, 1, 1, 0] * 10) == 0   # 0.857, lb 0.75
    # confident-first: the clean head of the list passes, the tail does not
    assert pv.clears([1] * 26 + [0] * 4) == 26
