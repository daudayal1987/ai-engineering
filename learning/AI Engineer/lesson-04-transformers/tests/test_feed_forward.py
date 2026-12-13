# Test these six properties:
# 1. Output shape is (4, 8).
# 2. Hidden layer shape is (4, 32).
# 3. ReLU converts negative numbers to zero.
# 4. ReLU preserves positive numbers.
# 5. Bias dimensions are correct.
# 6. Processing tokens together produces the same results as processing them individually with the same FFN.

from src.feed_forward import FeedForwardNetwork
import numpy as np

def test_output_shape():
    # Testing 1. Output shape is (4, 8).
    ffn = FeedForwardNetwork(d_model=8, d_ff=32, seed=42)
    X = np.random.default_rng(42).normal(size=(4, 8))
    output = ffn.forward(X)
    assert output.shape == (4, 8), f"Expected output shape (4, 8), got {output.shape}"

def test_hidden_layer_shape():
    # Testing 2. Hidden layer shape is (4, 32).
    ffn = FeedForwardNetwork(d_model=8, d_ff=32, seed=42)
    X = np.random.default_rng(42).normal(size=(4, 8))
    hidden = X @ ffn.W1 + ffn.b1
    assert hidden.shape == (4, 32), f"Expected hidden layer shape (4, 32), got {hidden.shape}"

def test_relu_behavior():
    # Testing 3. ReLU converts negative numbers to zero.
    ffn = FeedForwardNetwork(d_model=8, d_ff=32, seed=42)
    negative_input = np.array([-1, -2, -3])
    relu_output = ffn.relu(negative_input)
    assert np.all(relu_output == 0), f"Expected ReLU output to be all zeros for negative input, got {relu_output}"

    # Testing 4. ReLU preserves positive numbers.
    positive_input = np.array([1, 2, 3])
    relu_output = ffn.relu(positive_input)
    assert np.all(relu_output == positive_input), f"Expected ReLU output to preserve positive input, got {relu_output}"

def test_bias_dimensions():
    # Testing 5. Bias dimensions are correct.
    ffn = FeedForwardNetwork(d_model=8, d_ff=32, seed=42)
    assert ffn.b1.shape == (32,), f"Expected b1 shape (32,), got {ffn.b1.shape}"
    assert ffn.b2.shape == (8,), f"Expected b2 shape (8,), got {ffn.b2.shape}"

def test_individual_vs_batch_processing():
    # Testing 6. Processing tokens together produces the same results as processing them individually with the same FFN.
    ffn = FeedForwardNetwork(d_model=8, d_ff=32, seed=42)
    X = np.random.default_rng(42).normal(size=(4, 8))
    
    # Process tokens together
    batch_output = ffn.forward(X)
    
    # Process tokens individually
    individual_outputs = np.array([ffn.forward(X[i:i+1]) for i in range(X.shape[0])]).reshape(4, 8)
    
    assert np.allclose(batch_output, individual_outputs), "Batch processing and individual processing outputs do not match"
