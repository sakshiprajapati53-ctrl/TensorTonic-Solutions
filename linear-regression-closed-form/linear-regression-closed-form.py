import numpy as np

def linear_regression_closed_form(X: list, y: list) -> list:
    """
    Returns the optimal weight vector as a list.
    """
    X = np.asarray(X,dtype = float)
    y = np.asarray(y,dtype = float)
    x_ty_inv = np.linalg.inv(np.dot(X.T,X))
    x_ty = np.dot(X.T,y)
    w = np.dot(x_ty_inv,x_ty)
    return w.tolist()