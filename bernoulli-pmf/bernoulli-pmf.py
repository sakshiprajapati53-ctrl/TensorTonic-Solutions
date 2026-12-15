import numpy as np

def bernoulli_pmf_and_moments(x: list, p: float) -> dict:
    """
    Returns a dictionary with pmf, mean, and variance.
    """
    x = np.asarray(x)
    p = np.asarray(p)
    mean = float(p)
    variance = float(p*(1-p))
    pmf = []
    for i in x:
        if i == 0:
            pmf.append(1-p)
        elif i==1:
            pmf.append(p)
        else:
            pmf.append(0)
    return {"pmf":pmf,"mean":mean,"variance":variance}