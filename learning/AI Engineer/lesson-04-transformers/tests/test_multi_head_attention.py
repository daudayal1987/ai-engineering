
import numpy as np

from src.multi_head_attention import multi_head_attention


def test_output_shape():
    X = np.random.default_rng(1).normal(size=(4, 8))

    output, weights = multi_head_attention(X, 2)

    assert output.shape == (4, 8)


def test_number_of_heads():
    X = np.random.default_rng(1).normal(size=(4, 8))

    output, weights = multi_head_attention(X, 2)

    assert len(weights) == 2


def test_attention_weight_shapes():
    X = np.random.default_rng(1).normal(size=(4, 8))

    output, weights = multi_head_attention(X, 2)

    for attention in weights:
        assert attention.shape == (4, 4)


def test_attention_weights_sum_to_one():
    X = np.random.default_rng(1).normal(size=(4, 8))

    output, weights = multi_head_attention(X, 2)

    for attention in weights:
        assert np.allclose(
            attention.sum(axis=1),
            1.0
        )


def test_invalid_head_configuration():
    X = np.random.default_rng(1).normal(size=(4, 7))

    try:
        multi_head_attention(X, 2)
        assert False, "Expected ValueError"
    except ValueError:
        assert True
