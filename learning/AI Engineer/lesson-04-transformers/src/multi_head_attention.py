
import numpy as np

from src.attention import scaled_dot_product_attention


def multi_head_attention(X, num_heads, seed=42):
    """
    Simplified multi-head self-attention.

    Args:
        X: Input matrix (sequence_length, d_model)
        num_heads: Number of attention heads
        seed: Random seed for reproducibility

    Returns:
        output: Final projected representation
        all_attention_weights: Attention matrix for each head
    """

    sequence_length, d_model = X.shape

    # Validate dimensions
    if num_heads <= 0:
        raise ValueError("Number of heads must be a positive integer")
    
    if d_model % num_heads != 0:
        raise ValueError(
            "d_model must be divisible by num_heads"
        )

    d_head = d_model // num_heads

    rng = np.random.default_rng(seed)

    head_outputs = []
    all_attention_weights = []

    for head in range(num_heads):

        # TODO 1:
        # Initialize independent Wq, Wk and Wv matrices.
        # Each matrix should have shape (d_model, d_head) --> (8, 4).
        Wq = rng.normal(loc=0, scale=1.0/np.sqrt(d_model), size=(d_model, d_head)) 
        Wk = rng.normal(loc=0, scale=1.0/np.sqrt(d_model), size=(d_model, d_head))
        Wv = rng.normal(loc=0, scale=1.0/np.sqrt(d_model), size=(d_model, d_head))

        # TODO 2:
        # Project input X into Q, K and V --> (4, 4).
        # X.shape = (4, 8), Wq, Wk, Wv shape = (8, 4), so Q, K, V shapes will be (4, 4)
        Q = X @ Wq
        K = X @ Wk
        V = X @ Wv

        # TODO 3:
        # Apply scaled dot-product attention.
        head_output, attention_weights = scaled_dot_product_attention(Q, K, V)

        # TODO 4:
        # Store each head's output and attention weights.
        head_outputs.append(head_output)
        all_attention_weights.append(attention_weights)

    # TODO 5:
    # Concatenate all head outputs along the feature axis.
    # print(f"head_outputs {np.asarray(head_outputs)}, shape = {np.asarray(head_outputs).shape}")
    concatenated = np.concatenate(head_outputs, axis=1)

    # TODO 6:
    # Initialize output projection Wo with shape (d_model, d_model).
    Wo = rng.normal(loc=0.0, scale=1.0/np.sqrt(d_model), size=(d_model, d_model))

    # TODO 7:
    # Project concatenated output.
    output = concatenated @ Wo

    return output, all_attention_weights


if __name__ == "__main__":

    X = np.random.default_rng(10).normal(size=(4, 8))

    output, attention_weights = multi_head_attention(
        X,
        num_heads=2
    )

    print("Input shape:", X.shape)
    print("Number of heads:", len(attention_weights))

    for i, weights in enumerate(attention_weights):
        print(f"\nHead {i + 1} attention weights:")
        print(weights)

    print("\nFinal output:")
    print(output)

    print("\nFinal output shape:", output.shape)
