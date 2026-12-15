import numpy as np

def covariance_matrix(X: list) -> np.ndarray:
    """
    Returns the covariance matrix as a NumPy array.
    """
    X = np.asarray(X,dtype=float)
    Xc = X - np.mean(X,axis=0)
    s = np.dot(Xc.T,Xc) / (X.shape[0] - 1)
    return s