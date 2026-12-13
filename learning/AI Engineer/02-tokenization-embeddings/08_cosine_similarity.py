import numpy as np

A = np.array([1, 2, 3])
B = np.array([4, 5, 6])

# TODO17: Calculate the cosine similarity manually.
# Use the dot product divided by the product
# of the magnitudes of A and B.
a_dot_b = np.sum(A * B)
magnitude_A = np.sqrt(np.sum(A ** 2))
magnitude_B = np.sqrt(np.sum(B ** 2))
cosine_similarity_manual = a_dot_b / (magnitude_A * magnitude_B)

# TODO18: Calculate cosine similarity using
# normalized vectors.
normalized_A = A / magnitude_A
normalized_B = B / magnitude_B
cosine_similarity_normalized = np.sum(normalized_A * normalized_B)

# TODO19: Print both results.
print("Cosine Similarity (manual calculation):", cosine_similarity_manual)
print("Cosine Similarity (normalized vectors):", cosine_similarity_normalized)

# TODO20: Assert that both methods produce
# approximately the same result.
assert np.isclose(cosine_similarity_manual, cosine_similarity_normalized), "The two methods do not produce the same result."

# TODO21: Create two identical vectors.
# Verify that their cosine similarity is 1.
identical_A = np.array([1, 2, 3])
identical_B = np.array([1, 2, 3])
cosine_similarity_identical = np.sum(identical_A * identical_B) / (np.linalg.norm(identical_A) * np.linalg.norm(identical_B))
assert np.isclose(cosine_similarity_identical, 1.0), "Identical vectors should have a cosine similarity of 1."

# TODO22: Create two perpendicular vectors:
# [1, 0] and [0, 1].
# Verify that their cosine similarity is 0.
perpendicular_A = np.array([1, 0])
perpendicular_B = np.array([0, 1])
cosine_similarity_perpendicular = np.sum(perpendicular_A * perpendicular_B) / (np.linalg.norm(perpendicular_A) * np.linalg.norm(perpendicular_B))
assert np.isclose(cosine_similarity_perpendicular, 0.0), "Perpendicular vectors should have a cosine similarity of 0."

# TODO23: Create opposite vectors:
# [1, 0] and [-1, 0].
# Verify that their cosine similarity is -1.
opposite_A = np.array([1, 0])
opposite_B = np.array([-1, 0])
cosine_similarity_opposite = np.sum(opposite_A * opposite_B) / (np.linalg.norm(opposite_A) * np.linalg.norm(opposite_B))
assert np.isclose(cosine_similarity_opposite, -1.0), "Opposite vectors should have a cosine similarity of -1."



def calculate_cosine_similarity(A, B):
    # TODO24: Calculate the magnitude of A and B.
    magn_A = np.linalg.norm(A)
    magn_B = np.linalg.norm(B)
    
    # TODO25: Check whether either magnitude is zero.
    # If so, raise ValueError with a meaningful message.
    if np.isclose(magn_A, 0) or np.isclose(magn_B, 0):
        raise ValueError("Vectors must be non-zero.")

    if A.shape != B.shape:
        raise ValueError("Vectors must have the same shape.")

    # TODO26: Calculate and return cosine similarity.
    return np.dot(A, B) / (magn_A * magn_B)


try:
    result = calculate_cosine_similarity(np.array([1, 2]), np.array([0, 0]))
except ValueError as e:
    print("Error:", e)  # Expected: ValueError
