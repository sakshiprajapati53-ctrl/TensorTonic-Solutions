import numpy as np

def bootstrap_mean(x: list, n_bootstrap: int = 1000, ci: float = 0.95, seed: int = 0) -> dict:
    """
    Returns a dictionary with bootstrap_mean, lower, and upper.
    """
    rng = np.random.default_rng(seed=seed)
    alpha = (1 - ci) / 2
    x = np.asarray(x)
    mat = rng.integers(0,x.size,size=(n_bootstrap,x.size))
    means = x[mat].mean(axis=1)
    return {
        "bootstrap_mean": np.mean(means),
        "lower": np.quantile(means, alpha),
        "upper": np.quantile(means, 1 - alpha)
    }