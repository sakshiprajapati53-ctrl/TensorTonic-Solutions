import numpy as np

def angle_between_3d(v: list, w: list) -> float:
    """
    Returns the angle as a float.
    """
    v = np.asarray(v, dtype=float)
    w = np.asarray(w, dtype=float)
    norm = np.sqrt(np.sum(v ** 2))
    norm2 = np.sqrt(np.sum(w ** 2))
    if norm == 0 or norm2 == 0:
        return float(np.nan)
    cos = np.dot(v, w) / (norm * norm2)
    return float(np.arccos(np.clip(cos, -1.0, 1.0)))

    