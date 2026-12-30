import numpy as np

def r2_score(y_true: list, y_pred: list) -> float:
    """
    Returns the coefficient of determination as a Python float.
    """
    y = np.asarray(y_true,dtype = float)
    y1 = np.asarray(y_pred,dtype = float)
    if (y == y[0]).all():
        if (y1 == y1[0]).all():
            r2 = 1
        else: r2 = 0
    else: r2 = 1 - np.sum(np.square(y - y1)) / np.sum(np.square(y - np.mean(y)))
    return r2