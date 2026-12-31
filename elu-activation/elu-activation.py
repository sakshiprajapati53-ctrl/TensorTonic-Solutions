import math
import numpy as np

def elu(x: list, alpha: float = 1.0) -> list:
    """
    Returns ELU applied elementwise to the input values.
    """
    x = np.asarray(x,dtype = float)
    return np.where(x > 0, x , alpha*np.expm1(x)).tolist()
    