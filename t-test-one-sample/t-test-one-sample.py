import numpy as np

def t_test_one_sample(x: list, mu0: float) -> float:
    """
    Returns the t-statistic as a float.
    """
    x = np.asarray(x,dtype = float)
    return (np.mean(x) - mu0) / (np.std(x,ddof=1)/np.sqrt(len(x)))