import numpy as np

def apply_homogeneous_transform(T: list, points: list) -> np.ndarray:
    """
    Returns transformed points with shape (3,) or (N, 3).
    """
    T = np.asarray(T,dtype=float)
    pts = np.asarray(points,dtype=float)

    R = T[:3, :3]  # 3x3 linear transformation
    t = T[:3, 3]   # (3,) translation vector
    
    return pts @ R.T + t