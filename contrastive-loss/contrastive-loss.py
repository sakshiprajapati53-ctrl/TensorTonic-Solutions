import numpy as np

def contrastive_loss(a: list, b: list, y: list, margin: float = 1.0, reduction: str = "mean") -> float:
    """
    Returns the loss as a float.
    """
    t = 0.0
    a = np.asarray(a,dtype = float)
    b = np.asarray(b,dtype = float)
    y = np.asarray(y,dtype = float)
    d = np.linalg.norm(a - b, axis=-1)
    l = y*(d**2) + ((1-y)*np.maximum(0,margin - d)**2)
    if reduction == "mean":
        return np.mean(l)
    else:
        return np.sum(l)