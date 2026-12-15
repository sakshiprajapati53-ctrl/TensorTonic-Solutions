import numpy as np

def pearson_correlation(X: list) -> np.ndarray:
    """
    Returns the correlation matrix as a NumPy array.
    """
    x = np.asarray(X)
    N = x.shape[0]
    c = X - np.mean(X,axis = 0)
    cov = (c.T @ c) / (N-1)
    # Multiplying the transposed centered matrix (c.T) by c using @ (matrix multiplication) calculates the sum of cross-products for every pair of columns.
	#Dividing by N - 1 applies Bessel's correction for sample covariance.

    den = np.sqrt(np.diag(cov))
    corr = cov/(np.outer(den,den))
    return corr