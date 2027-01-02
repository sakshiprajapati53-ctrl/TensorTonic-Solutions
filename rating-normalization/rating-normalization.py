import numpy as np
def rating_normalization(matrix: list) -> list:
    """
    Returns the mean-centered user-item matrix.
    """
    matrix = np.asarray(matrix,dtype = float)
    r = matrix != 0
    count = r.sum(axis=1,keepdims=True)
    means = matrix.sum(axis=1,keepdims=True) / np.maximum(count,1)
    return np.where(r,matrix-means,0.0).tolist()