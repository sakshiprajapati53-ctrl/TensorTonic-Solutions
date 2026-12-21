import numpy as np

def ridge_regression(X: list, y: list, lam: float) -> list:
    """
    Returns the ridge-regression weight vector.
    """
    X = np.asarray(X,dtype = float)
    y = np.asarray(y,dtype = float)
    return np.linalg.inv((X.T @ X)+(lam*np.identity(X.shape[1]))) @ (X.T @ y)