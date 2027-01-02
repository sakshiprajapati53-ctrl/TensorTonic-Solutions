def interaction_features(X: list) -> list:
    """
    Returns original features followed by unique pairwise products.
    """
    ans = []
    for row in X:
        d = len(row)
        interactions = []
        for i in range(d):
            for j in range(i+1,d):
                interactions.append(row[i]*row[j])
        ans.append(list(row) + interactions)
    return ans
        