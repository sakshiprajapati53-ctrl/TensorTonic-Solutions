import numpy as np

def apply_homogeneous_transform(T: list, points: list) -> np.ndarray:
    """
    Returns transformed points with shape (3,) or (N, 3).
    """
    T = np.asarray(T)
    points = np.asarray(points)
    m = np.atleast_2d(points).shape[0]
    if points.ndim == 1:
        points = np.append(points, 1)
    else:
        points = np.hstack([points, np.ones((m, 1))])
    return np.transpose(np.matmul(T, np.transpose(points))[:-1])