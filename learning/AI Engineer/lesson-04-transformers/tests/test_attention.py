
import numpy as np

from src.attention import (
    calculate_attention_scores,
    scale_attention_scores,
    softmax,
    scaled_dot_product_attention
)


def test_attention_score_shape():
    Q = np.random.rand(3, 2)
    K = np.random.rand(3, 2)

    scores = calculate_attention_scores(Q, K)

    assert scores.shape == (3, 3)


def test_softmax_row_sums():
    x = np.array([
        [1, 2, 3],
        [4, 5, 6]
    ])

    result = softmax(x)

    assert np.allclose(result.sum(axis=1), 1.0)


def test_attention_output_shape():
    Q = np.random.rand(3, 2)
    K = np.random.rand(3, 2)
    V = np.random.rand(3, 4)

    output, weights = scaled_dot_product_attention(Q, K, V)

    assert output.shape == (3, 4)
    assert weights.shape == (3, 3)


def test_attention_weights_are_valid():
    Q = np.random.rand(3, 2)
    K = np.random.rand(3, 2)
    V = np.random.rand(3, 2)

    output, weights = scaled_dot_product_attention(Q, K, V)

    assert np.all(weights >= 0)
    assert np.allclose(weights.sum(axis=1), 1.0)
    assert np.all(np.isfinite(output))
