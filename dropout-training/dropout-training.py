import numpy as np

def dropout(
    x: list,
    p: float = 0.5,
    rng: np.random.Generator = None,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Returns (output, dropout_pattern) as NumPy arrays matching the shape of x.
    """
    x = np.asarray(x,dtype=float)
    mask = rng.random(x.shape)
    keep = 1-p
    mask = mask > p
    mask = mask/keep
    x = x*mask
    return x,mask
    