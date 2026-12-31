import numpy as np

def pca_projection(X: list, k: int) -> list:
    """
    Returns the centered data projected onto the top components.
    """
    x = np.asarray(X,dtype = float)
    mean = np.mean(x,axis = 0)
    x_centered = x - mean
    covariance = np.cov(x_centered,rowvar = False)
    eigen_values , eigen_vectors = np.linalg.eigh(covariance)
    idx = np.argsort(eigen_values)[::-1]
    eigen_vectors = eigen_vectors[:, idx]
    component = eigen_vectors[:, :k]
    project_data = x_centered @ component
    return project_data