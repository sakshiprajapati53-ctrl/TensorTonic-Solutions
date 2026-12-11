import numpy as np

def contrastive_loss(a: list, b: list, y: list, margin: float = 1.0, reduction: str = "mean") -> float:
    """
    Returns the loss as a float.
    """
    a = np.asarray(a)
    b = np.asarray(b)
    y = np.asarray(y)
    d = np.linalg.norm(np.atleast_2d(a) - np.atleast_2d(b), axis = 1)
    l = (y*(d**2) + ((1-y) * np.maximum(0,margin - d)**2)).astype(float)
    if reduction == "mean":
        return np.mean(l)
    else:
        return np.sum(l)