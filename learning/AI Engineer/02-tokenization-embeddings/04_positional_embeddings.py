import numpy as np

rng = np.random.default_rng(seed=42)

SEQUENCE_LENGTH = 3
EMBEDDING_DIM = 4

# Simulate token embeddings
token_embeddings = rng.normal(
    size=(SEQUENCE_LENGTH, EMBEDDING_DIM)
)

# 1: Create positional embeddings
# Hint: use rng.normal() with the same shape
positional_embeddings = rng.normal(
    size=(SEQUENCE_LENGTH, EMBEDDING_DIM)
)

# 2: Add token embeddings and positional embeddings
combined_embeddings = token_embeddings + positional_embeddings

# 3: Print both matrix shapes
print("Token Embeddings Shape:", token_embeddings.shape)
print("Positional Embeddings Shape:", positional_embeddings.shape)
print("Combined embeddings Shape:", combined_embeddings.shape)

# 4: Print the combined embeddings
print("\nToken embeddings:\n", token_embeddings)
print("\nPositional embeddings:\n", positional_embeddings)
print("\nCombined embeddings:\n", combined_embeddings)



### Additional experiment — Same token, different positions
# Simulate the same token appearing at positions 0 and 2
same_token_embedding = np.array([0.2, 0.5, 0.1, 0.8])

position_0 = positional_embeddings[0]
position_2 = positional_embeddings[2]

representation_0 = same_token_embedding + position_0
representation_2 = same_token_embedding + position_2

print("\nSame token at position 0:", representation_0)
print("Same token at position 2:", representation_2)

print(
    "\nAre representations equal?",
    np.allclose(representation_0, representation_2)
)

# There are different ways to provide positional information:
# - Learned absolute positional embeddings — position vectors are learned during training.
# - Sinusoidal positional embeddings — position vectors are generated using mathematical functions.
# - RoPE (Rotary Positional Embeddings) — positional information is incorporated by rotating query and key representations.