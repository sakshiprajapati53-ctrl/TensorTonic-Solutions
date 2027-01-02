def gae(rewards: list, values: list, gamma: float, lam: float) -> list:
    """
    Returns the generalized advantage estimate at every timestep.
    """
    n = len(rewards)
    adv = [0.0]*n
    last_adv = 0.0
    for i in range(n-1,-1,-1):
        d = rewards[i] + gamma * values[i+1] - values[i]
        adv[i] = d + gamma * lam * last_adv
        last_adv = adv[i]
    return adv