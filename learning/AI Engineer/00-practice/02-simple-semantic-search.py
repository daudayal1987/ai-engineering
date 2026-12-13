import numpy as np

def reorder_on_values(dictionary):
    return dict(sorted(dictionary.items(), key=lambda item: item[1], reverse=True))

def semantic_search(query, documents):
    if not documents:
        return {}

    q = np.asarray(query, dtype=np.float32)
    doc_ids = list(documents.keys())
    D = np.asarray(list(documents.values()), dtype=np.float32)
    if q.ndim != 1 or D.ndim != 2 or q.shape != D[0].shape:
        raise ValueError(f"Expected 1D query and (N, {q.shape[0]}) documents, got {q.shape} and {D.shape}")

    q_norms = np.linalg.norm(q)
    d_norms = np.linalg.norm(D, axis=1) # (N,)
    if q_norms == 0 or np.any(d_norms == 0):
        raise ValueError("Vectors cannot be zero vectors")

    # print(f"{D} {D.shape} {q} {q.shape}")
    scores = (D @ q) / (q_norms * d_norms)
    return reorder_on_values(dict(zip(doc_ids, scores.tolist())))


result = semantic_search(
    documents = {
        "doc1": [0.1, 0.2, 0.3],
        "doc2": [0.9, 0.8, 0.7],
        "doc3": [0.2, 0.1, 0.3],
    },
    query = [0.15, 0.2, 0.25]
)

print(f"Result: {result}")