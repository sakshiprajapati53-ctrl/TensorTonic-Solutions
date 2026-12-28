import numpy as np

def q_learning_update(Q: list, s: int, a: int, r: float, s_next: int, alpha: float, gamma: float) -> np.ndarray:
    """
    Returns a NumPy array with the same shape as Q.
    """
    best_next = Q[s_next][0]
    for value in Q[s_next]:
        if value > best_next:
            best_next = value
    target = r + gamma * best_next
    table = []
    for row in Q:
        table.append(list(row))
    table[s][a] = table[s][a] + alpha * (target - table[s][a])
    return np.array(table, dtype=float)
