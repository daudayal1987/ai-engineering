import numpy as np


# ==========================================
# MILESTONE 1: UNDERSTANDING EMBEDDINGS
# Assignment 01: Token and Sentence Embeddings
# ==========================================


# TODO 1:
# Create a list containing these four tokens:
# "I", "love", "machine", "learning"
tokens = ["I", "love", "machine", "learning"]

# TODO 2:
# Create a NumPy embedding matrix using these vectors:
#
# I        -> [0.1, 0.2, 0.3]
# love     -> [0.4, 0.5, 0.6]
# machine  -> [0.7, 0.8, 0.9]
# learning -> [0.2, 0.3, 0.4]
#
# Expected shape: (4, 3)
embedding_matrix = np.array([
    [0.1, 0.2, 0.3],
    [0.4, 0.5, 0.6],
    [0.7, 0.8, 0.9],
    [0.2, 0.3, 0.4]
])


# TODO 3:
# Print the embedding matrix.
print(f"Embedding Matrix:\n{embedding_matrix}\n")


# TODO 4:
# Print the following:
# - Number of tokens
# - Embedding dimension
# - Shape of the embedding matrix
print(f"Number of tokens: {len(tokens)}")
print(f"Embedding dimension: {embedding_matrix.shape[1]}")
print(f"Shape of embedding matrix: {embedding_matrix.shape}\n")

# TODO 5:
# Implement mean pooling manually using NumPy.
#
# Calculate the average vector across all four token embeddings.
# Store the result in a variable named:
# sentence_embedding
sentence_embedding = np.mean(embedding_matrix, axis=0)

# TODO 6:
# Print the sentence embedding.
print(f"Sentence Embedding:\n{sentence_embedding}\n")

# TODO 7:
# Print the shape of sentence_embedding.
#
# Expected shape: (3,)
print(f"Shape of sentence embedding: {sentence_embedding.shape}\n")

# TODO 8:
# Write assertions to verify:
# - There are exactly 4 tokens.
# - Embedding matrix shape is (4, 3).
# - Sentence embedding shape is (3,).
# - Sentence embedding contains the correct mean values.
#
# Use np.testing.assert_allclose() for numerical validation.

assert len(tokens) == 4, "Number of tokens is not 4."
assert embedding_matrix.shape == (4, 3), "Embedding matrix shape is not (4, 3)."
assert sentence_embedding.shape == (3,), "Sentence embedding shape is not (3,)."
assert np.allclose(sentence_embedding, np.array([0.35, 0.45, 0.55]), rtol=1e-5), "Sentence embedding values are incorrect."

# np.testing.assert_equal(len(tokens), 4)
# np.testing.assert_equal(embedding_matrix.shape, (4, 3))
# np.testing.assert_equal(sentence_embedding.shape, (3,))
# np.testing.assert_allclose(sentence_embedding, np.array([0.35, 0.45, 0.55]), rtol=1e-5)

assert len(tokens) == embedding_matrix.shape[0], "Number of tokens does not match the number of rows in the embedding matrix."


# TODO 9:
# Print a success message after all assertions pass.
print("All assertions passed successfully! The embeddings are correct.")