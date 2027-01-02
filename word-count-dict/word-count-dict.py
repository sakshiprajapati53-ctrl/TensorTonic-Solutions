from collections import Counter
def word_count_dict(sentences: list) -> dict:
    """
    Returns a dictionary of token counts.
    """
    counts = Counter()
    for s in sentences:
        counts.update(s)
    return dict(counts)


    