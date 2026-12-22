# Padding tokens are extra tokens added to a sentence so that all sentences in a batch have the same length.
import math

def create_chunk_embeddings(chunks, token_embeddings, attention_masks):
    records = []
    for chunks, vectors,mask in zip(chunks,token_embeddings,attention_masks):
        # zip() combines corresponding elements from all three lists.
        #- First chunk + first token vectors + first mask.
        #- Second chunk + second token vectors + second mask.
        real_vectors = [vector for vector, keep in zip(vectors,mask) if keep == 1]
        dimension = len(vectors[0])
        pooled = [
            sum(vector[index] for vector in real_vectors) / len(real_vectors)
            for index in range(dimension)
        ]
        # First dimension:-\[(3+0)/2=1.5\] = 1.5
        #Second dimension:\[(0+4)/2=2\] = 2.0
        # pooled = [1.5, 2.0]
        norm = math.sqrt(sum(value * value for value in pooled))
        # \[\sqrt{1.5^2+2^2}=2.5\]
        embedding = [value / norm for value in pooled] if norm else [0.0] * dimension
        # [1.5 / 2.5, 2.0 / 2.5] output [0.6, 0.8]
        record = dict(chunks)
        record["embedding"] = embedding
        records.append(record)

    return records