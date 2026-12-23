import numpy as np

def hinge_loss(y_true: list, y_score: list, margin: float = 1.0, reduction: str = "mean") -> float:
    """
    Returns the loss as a float.
    """
    t= 0.0
    y_true = np.asarray(y_true,dtype = float)
    y_score = np.asarray(y_score,dtype = float)
    for label,score in zip(y_true,y_score):
        l = margin - label*score
        if l > 0:
            t += l
    if reduction == "mean":
        return t/len(y_true)
    return t