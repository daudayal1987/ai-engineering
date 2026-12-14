# Your tests should cover:
# Test	Expected
# Output shape	(4, 8)
# Attention head count	2
# Attention matrix shape	(4, 4) per head
# Attention row sums	Approximately 1
# Numerical stability	No NaN or infinity
# Invalid head count	Raises ValueError
# Reproducibility	Same seed produces same output

from src.transformer_block import transformer_encoder_block
import numpy as np

def test_output_shape():
    # Testing 1. Output shape
    rng = np.random.default_rng(42)
    embeddings = rng.normal(size=(4, 8))
    output, _ = transformer_encoder_block(
        embeddings=embeddings,
        num_heads=2,
        d_ff=32,
        seed=42
    )
    assert output.shape == (4, 8), f"Expected output shape (4, 8), but got {output.shape}"

def test_attention_head_count():
    # Testing 2. Attention head count
    rng = np.random.default_rng(42)
    embeddings = rng.normal(size=(4, 8))
    _, attention_weights = transformer_encoder_block(
        embeddings=embeddings,
        num_heads=2,
        d_ff=32,
        seed=42
    )
    assert len(attention_weights) == 2, f"Expected 2 attention heads, but got {len(attention_weights)}"

def test_attention_matrix_shape():
    # Testing 3. Attention matrix shape
    rng = np.random.default_rng(42)
    embeddings = rng.normal(size=(4, 8))
    _, attention_weights = transformer_encoder_block(
        embeddings=embeddings,
        num_heads=2,
        d_ff=32,
        seed=42
    )
    for i, weights in enumerate(attention_weights):
        assert weights.shape == (4, 4), f"Expected attention matrix shape (4, 4) for head {i}, but got {weights.shape}" 

def test_attention_row_sums():
    # Testing 4. Attention row sums
    rng = np.random.default_rng(42)
    embeddings = rng.normal(size=(4, 8))
    _, attention_weights = transformer_encoder_block(
        embeddings=embeddings,
        num_heads=2,
        d_ff=32,
        seed=42
    )
    for i, weights in enumerate(attention_weights):
        row_sums = np.sum(weights, axis=1)
        assert np.allclose(row_sums, 1, atol=1e-5), f"Expected row sums to be approximately 1 for head {i}, but got {row_sums}"

def test_numerical_stability():
    # Testing 5. Numerical stability
    rng = np.random.default_rng(42)
    embeddings = rng.normal(size=(4, 8))
    output, attention_weights = transformer_encoder_block(
        embeddings=embeddings,
        num_heads=2,
        d_ff=32,
        seed=42
    )
    assert not np.isnan(output).any(), "Output contains NaN values"
    assert not np.isinf(output).any(), "Output contains infinity values"
    for i, weights in enumerate(attention_weights):
        assert not np.isnan(weights).any(), f"Attention weights for head {i} contain NaN values"
        assert not np.isinf(weights).any(), f"Attention weights for head {i} contain infinity values"   

def test_invalid_head_count():
    # Testing 6. Invalid head count
    rng = np.random.default_rng(42)
    embeddings = rng.normal(size=(4, 8))
    try:
        transformer_encoder_block(
            embeddings=embeddings,
            num_heads=0,  # Invalid head count
            d_ff=32,
            seed=42
        )
        assert False, "Expected ValueError for invalid head count, but no error was raised"
    except ValueError as e:
        assert str(e) == "Number of heads must be a positive integer", f"Unexpected error message: {str(e)}"    

def test_reproducibility():
    # Testing 7. Reproducibility
    rng = np.random.default_rng(42)
    embeddings = rng.normal(size=(4, 8))
    output1, attention_weights1 = transformer_encoder_block(
        embeddings=embeddings,
        num_heads=2,
        d_ff=32,
        seed=42
    )
    output2, attention_weights2 = transformer_encoder_block(
        embeddings=embeddings,
        num_heads=2,
        d_ff=32,
        seed=42
    )
    assert np.allclose(output1, output2), "Outputs are not the same for the same seed"
    for i in range(len(attention_weights1)):
        assert np.allclose(attention_weights1[i], attention_weights2[i]), f"Attention weights for head {i} are not the same for the same seed"  
