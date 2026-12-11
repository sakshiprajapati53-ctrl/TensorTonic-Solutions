import numpy as np

def dice_loss(p: list, y: list, eps: float = 1e-8) -> float:
    """
    Returns the loss as a float.
    """
    y = np.asarray(y,dtype=float)
    p = np.asarray(p,dtype=float)
    D = (2*np.sum(p*y) + eps) /(np.sum(p)+np.sum(y)+eps)
    l = float(1- D)
    return l