import numpy as np
from gnnsocial.core import aggregate

def test_aggregate_shape():
    adj = np.array([[0, 1], [1, 0]], dtype=float)
    x = np.array([[1.0, 0.0], [0.0, 1.0]])
    out = aggregate(adj, x)
    assert out.shape == (2, 2)
