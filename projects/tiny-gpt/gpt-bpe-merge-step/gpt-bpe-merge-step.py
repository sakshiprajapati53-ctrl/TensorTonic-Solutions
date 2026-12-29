def merge_most_frequent(ids: list, new_id: int) -> tuple:
    """
    Returns (pair, new_ids): the most frequent neighbouring pair and the list with it merged.
    """
    count = {}
    for pair in zip(ids,ids[1:]):
        count[pair] = count.get(pair,0)+1
    pair = max(count,key=count.get)
    merge , i = [],0
    while i<len(ids):
        if i+1 <len(ids) and (ids[i],ids[i+1]) == pair:
            merge.append(new_id)
            i +=2
        else:
            merge.append(ids[i])
            i +=1
    return pair,merge