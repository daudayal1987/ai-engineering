
import numpy as np


def calculate_attention_scores(Q, K):
    """
    Calculate Q multiplied by the transpose of K.
    """
    # TODO 1: Calculate Q @ K.T
    return Q @ K.T


def scale_attention_scores(scores, d_k):
    """
    Scale attention scores by sqrt(d_k).
    """
    # TODO 2: Divide scores by sqrt(d_k)
    return scores / np.sqrt(d_k)


def softmax(x):
    """
    Calculate numerically stable softmax.
    """
    # TODO 3: Subtract the maximum before exponentiation.
    x = x - np.max(x, axis=1, keepdims=True)
    x_exp = np.exp(x)
    x_exp_sum = np.sum(x_exp, axis=1, keepdims=True)
    return x_exp / x_exp_sum


def scaled_dot_product_attention(Q, K, V):
    """
    Implement scaled dot-product attention.

    Return:
        output: Weighted value vectors.
        attention_weights: Softmax attention matrix.
    """

    # TODO 4: Calculate attention scores.
    attention_scores = calculate_attention_scores(Q, K)

    # TODO 5: Scale attention scores.
    attention_scores_scaled = scale_attention_scores(attention_scores, K.shape[1])

    # TODO 6: Apply softmax.
    attention_weights = softmax(attention_scores_scaled)

    # TODO 7: Multiply attention weights by V.
    output = attention_weights @ V

    # TODO 8: Return output and attention weights.

    return output, attention_weights


if __name__ == "__main__":

    Q = np.array([
        [1, 0],
        [0, 1],
        [1, 1]
    ], dtype=float)

    K = np.array([
        [1, 0],
        [0, 1],
        [1, 1]
    ], dtype=float)

    V = np.array([
        [10, 0],
        [0, 10],
        [5, 5]
    ], dtype=float)

    output, weights = scaled_dot_product_attention(Q, K, V)

    print("Attention weights:")
    print(weights)

    print("\nAttention output:")
    print(output)

    print("\nRow sums:")
    print(weights.sum(axis=1))
