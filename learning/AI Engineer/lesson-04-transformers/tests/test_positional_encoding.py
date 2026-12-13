############################
#Implement tests for:
#1. Correct matrix dimensions.
#2. Position zero.
#3. Values remaining between -1 and 1.
#4. Even dimensions containing sine values.
#5. Odd dimensions containing cosine values.
#6. Correct addition of embeddings and positional encodings.
#Important mathematical check:
#
#At position zero:
#sin(0)=0
#cos(0)=1
#
#Therefore, for an embedding dimension of 8:
#PE(0)=[0,1,0,1,0,1,0,1]
#
#Your implementation should reproduce this exactly, up to floating-point precision.

from src.positional_encoding import positional_encoding, add_positional_encoding
import numpy as np 

def test_positional_encoding_shape():
    # Testing (1.) Correct matrix dimensions.
    seq_len = 10
    d_model = 16
    encoding = positional_encoding(seq_len, d_model)
    assert encoding.shape == (seq_len, d_model), f"Expected shape {(seq_len, d_model)}, got {encoding.shape}"

def test_positional_encoding_position_zero():
    # Testing (2.) Position zero.
    seq_len = 1
    d_model = 8
    encoding = positional_encoding(seq_len, d_model)
    expected = np.array([0, 1, 0, 1, 0, 1, 0, 1]).reshape(1, -1)
    np.testing.assert_allclose(encoding, expected)

def test_positional_encoding_value_range():
    # Testing (3.) Values remaining between -1 and 1.
    seq_len = 50
    d_model = 64
    encoding = positional_encoding(seq_len, d_model)
    assert np.all((encoding >= -1) & (encoding <= 1)), "Values are not in the range [-1, 1]"

def test_positional_encoding_even_odd():
    # Testing (4.) Even dimensions containing sine values and (5.) Odd dimensions containing cosine values.
    seq_len = 10
    d_model = 8
    encoding = positional_encoding(seq_len, d_model)
    
    # Check even indices for sine values
    even_indices = encoding[:, 0::2]
    assert np.all(np.isclose(even_indices, np.sin(np.arange(seq_len)[:, np.newaxis] * (1 / np.power(10000, 2 * (np.arange(d_model)[np.newaxis, :] // 2) / d_model))[:, 0::2]))), "Even indices do not contain correct sine values"
    
    # Check odd indices for cosine values
    odd_indices = encoding[:, 1::2]
    assert np.all(np.isclose(odd_indices, np.cos(np.arange(seq_len)[:, np.newaxis] * (1 / np.power(10000, 2 * (np.arange(d_model)[np.newaxis, :] // 2) / d_model))[:, 1::2]))), "Odd indices do not contain correct cosine values"

def test_add_positional_encoding():
    # Testing (6.) Correct addition of embeddings and positional encodings.
    seq_len = 5
    d_model = 8
    embeddings = np.random.rand(seq_len, d_model)
    encoding = positional_encoding(seq_len, d_model)
    
    combined = add_positional_encoding(embeddings, encoding)
    
    expected = embeddings + encoding
    np.testing.assert_allclose(combined, expected, err_msg="Positional encoding addition is incorrect")

def test_important_mathematical_check():
    # Important mathematical check for position zero.
    seq_len = 1
    d_model = 8
    encoding = positional_encoding(seq_len, d_model)
    expected = np.array([0, 1, 0, 1, 0, 1, 0, 1]).reshape(1, -1)
    np.testing.assert_allclose(encoding, expected, err_msg="Position zero encoding is incorrect")