def target_encoding(categories: list, targets: list) -> list:
    """
    Returns each category replaced by its mean target.
    """
    sum ,count = {},{}
    for cat,y in zip(categories,targets):
        sum[cat] = sum.get(cat,0)+y # 0 if category hasn't seen yet 
        count[cat] = count.get(cat,0)+1 # 1 if category has seen
    target_encode = [sum[cat] / count[cat] for cat in categories]
    return target_encode