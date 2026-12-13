import numpy as np

rng = np.random.default_rng(seed=42)

# Create a tiny embedding matrix
embedding_matrix = rng.normal(size=(5, 3))

# Simulate gradients
gradients = rng.normal(size=(5, 3))

# Learning rate
learning_rate = 0.01

# TODO 1: Save a copy of the original embedding matrix
original_embedding_matrix = embedding_matrix.copy()

# TODO 2: Update the embedding matrix using gradient descent
embedding_matrix = embedding_matrix - (learning_rate * gradients)

# TODO 3: Print the original matrix
print("Original Embedding Matrix:")
print(original_embedding_matrix)

# TODO 4: Print the updated matrix
print("\nUpdated Embedding Matrix:")
print(embedding_matrix)

# TODO 5: Calculate the difference between both matrices
difference = original_embedding_matrix - embedding_matrix
print("\nDifference between Matrices:")
print(difference)