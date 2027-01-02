import numpy as np
def mean_rating_imputation(ratings_matrix: list, mode: str) -> list:
    """
    Returns a copy with missing ratings replaced by user or item means.
    """
    r = np.array(ratings_matrix,dtype = float)
    rated = r != 0
    axis=1 if mode == "user" else 0
    counts = rated.sum(axis=axis,keepdims=True)
    means = r.sum(axis=axis,keepdims=True) / np.maximum(counts,1)
    return np.where(rated,r,means).tolist()