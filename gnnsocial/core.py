import numpy as np

def aggregate(adj: np.ndarray, features: np.ndarray) -> np.ndarray:
    deg = adj.sum(axis=1, keepdims=True)
    deg[deg == 0] = 1
    norm = adj / deg
    return norm @ features

def two_hop(adj: np.ndarray, features: np.ndarray) -> np.ndarray:
    h1 = aggregate(adj, features)
    return aggregate(adj, h1)
