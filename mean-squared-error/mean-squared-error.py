import numpy as np

def mean_squared_error(y_pred: list, y_true: list) -> float:
    """
    Returns the error as a float.
    """
    
    x = np.asarray(y_pred) - np.asarray(y_true)
    mse = float(np.mean((x**2)))
    return mse