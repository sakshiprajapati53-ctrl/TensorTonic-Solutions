import numpy as np

def entropy_node(y: list[int]) -> float:
    """
    Returns the Shannon entropy as a Python float.
    """
    y = np.asarray(y)
    _, counts = np.unique(y,return_counts=True)
    p = counts/y.shape[0]
    h = np.sum(p*np.log2(p))
    return -h