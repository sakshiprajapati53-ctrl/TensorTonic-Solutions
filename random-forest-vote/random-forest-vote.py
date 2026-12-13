def random_forest_vote(predictions: list) -> list:
    """
    Returns the majority-vote label for every sample.
    """
    result = []
    for sample in zip(*predictions): # zip() is used to combine elements from multiple lists position-wise.
        sorted_votes = sorted(sample)
        result.append(
            max(set(sorted_votes), key=lambda x: (sorted_votes.count(x), -x))
        )
    return result