# Your tests must verify:
# Test	Expected result
# Residual addition	Correct element-wise sum
# Residual shape mismatch	Raises ValueError
# LayerNorm shape	Output shape equals input shape
# LayerNorm mean	Each token's normalized features have mean approximately 0
# LayerNorm variance	Each token's normalized features have variance approximately 1
# Custom gamma and beta	Correct scale and shift are applied
# Numerical stability	No NaN or infinity for constant inputs

# For the variance test, use a tolerance such as atol=1e-5. Constant inputs should also work because of epsilon.

from src.normalization import residual_add, layer_norm
import numpy as np

def test_residual_add():
    # Test 1: Correct element-wise sum
    x = np.array([[1, 2, 3]])
    sublayer_output = np.array([[4, 5, 6]])
    expected_output = np.array([[5, 7, 9]])
    assert np.array_equal(residual_add(x, sublayer_output), expected_output), "Residual addition failed"

    # Test 2: Raises ValueError for shape mismatch
    x_mismatch = np.array([[1, 2]])
    sublayer_output_mismatch = np.array([[3, 4, 5]])
    try:
        residual_add(x_mismatch, sublayer_output_mismatch)
        assert False, "Expected ValueError for shape mismatch"
    except ValueError:
        pass

def test_layer_norm():
    # Test 3: Output shape equals input shape
    x = np.array([[1, 2, 3], [4, 5, 6]])
    output = layer_norm(x)
    assert output.shape == x.shape, "LayerNorm output shape mismatch"

    # Test 4: Each token's normalized features have mean approximately 0
    mean = np.mean(output, axis=-1)
    assert np.allclose(mean, 0, atol=1e-5), "LayerNorm mean is not approximately 0"

    # Test 5: Each token's normalized features have variance approximately 1
    variance = np.var(output, axis=-1)
    assert np.allclose(variance, 1, atol=1e-5), "LayerNorm variance is not approximately 1"


    # Test 6: Correct scale and shift are applied with custom gamma and beta
    gamma = np.array([1, 2, 3])
    beta = np.array([0.5, 1.5, 2.5])
    output_custom = layer_norm(x, gamma=gamma, beta=beta)
    expected_output_custom = gamma * (output) + beta
    assert np.allclose(output_custom, expected_output_custom), "Custom gamma and beta not applied correctly"

    # Test 7: No NaN or infinity for constant inputs
    constant_input = np.array([[5, 5, 5], [5, 5, 5]])
    output_constant = layer_norm(constant_input)
    assert not np.isnan(output_constant).any(), "NaN found in LayerNorm output for constant input"
    assert not np.isinf(output_constant).any(), "Infinity found in LayerNorm output for constant input"


def test_layer_norm_invalid_gamma_shape():
    x = np.array([[1, 2, 3], [4, 5, 6]])
    gamma = np.array([1, 2])

    try:
        layer_norm(x, gamma=gamma)
        assert False, "Expected ValueError"
    except ValueError:
        pass


def test_layer_norm_invalid_beta_shape():
    x = np.array([[1, 2, 3], [4, 5, 6]])
    beta = np.array([1, 2])

    try:
        layer_norm(x, beta=beta)
        assert False, "Expected ValueError"
    except ValueError:
        pass