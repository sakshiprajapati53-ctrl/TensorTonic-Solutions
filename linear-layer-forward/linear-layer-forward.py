def linear_layer_forward(X: list, W: list, b: list) -> list:
    """
    Returns the affine transformation for every input row.
    """
    x = np.asarray(X,dtype = int)
    w = np.asarray(W,dtype = int)
    b = np.asarray(b,dtype = int)
    y = x@w + b
    return y.tolist()
