import numpy as np
import math

def rotate_around_z(points: list, theta: float) -> np.ndarray:
    """
    Returns a NumPy array with the same shape as points.
    """
    cosine = math.cos(theta)
    sine = math.sin(theta)
    def rotate(point):
        x, y, z = point
        return [x * cosine - y * sine, x * sine + y * cosine,z]

    if not isinstance(points[0], list):
        return np.array(rotate(points))
    rotated = []
    for point in points:
        rotated.append(rotate(point))
    return np.array(rotated)