import numpy as np

def huber_loss(y_true: list, y_pred: list, delta: float = 1.0) -> float:
    """
    Returns the loss as a float.
    """
    y = np.asarray(y_true,dtype=float)
    y1 = np.asarray(y_pred,dtype=float)
    e = np.abs(y - y1)
    loss = np.where(e <= delta,0.5*e**2,delta*(e-0.5*delta))
    return np.mean(loss)