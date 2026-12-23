import math
import numpy as np

def gelu(x: list) -> np.ndarray:
    """
    Returns a NumPy array with the same shape as x.
    """
    x= np.asarray(x,dtype=float)
    erf = np.vectorize(math.erf)(x / (math.sqrt(2)))
    g = (x/2)*(1+erf)
    return g