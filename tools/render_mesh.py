"""Display-only mesh smoothing, shared by the video tools (no GPU needed)."""
import numpy as np
from scipy.sparse import coo_matrix


def smooth(v, f, n=12):
    """Taubin smoothing: removes voxel ridges without shrinking. Display only, not used for numbers."""
    e = np.concatenate([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]]); e = np.concatenate([e, e[:, ::-1]])
    A = coo_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), shape=(len(v),) * 2).tocsr()
    deg = np.asarray(A.sum(1)).clip(1)
    for _ in range(n):
        for lam in (.6, -.63):
            v = v + lam * (A @ v / deg - v)
    return v
