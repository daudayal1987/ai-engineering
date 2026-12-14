import numpy as np

def residual_add(x, sublayer_output):
    # TODO 1: Check that both shapes match.
    # TODO 2: Raise ValueError if they don't.
    if x.shape != sublayer_output.shape:
        raise ValueError("Shape for both X and sublayer_output must be same")
    # TODO 3: Return the element-wise sum.
    return x + sublayer_output


def layer_norm(x, gamma=None, beta=None, epsilon=1e-5):
    d_model = x.shape[-1]

    if gamma is None:
        gamma = np.ones(d_model)

    if beta is None:
        beta = np.zeros(d_model)

    if gamma.shape != (d_model,):
        raise ValueError("Gamma must have shape (d_model,)")

    if beta.shape != (d_model,):
        raise ValueError("Beta must have shape (d_model,)")

    mu = np.mean(x, axis=-1, keepdims=True)
    variance = np.var(x, axis=-1, keepdims=True)

    x_norm = (x - mu) / np.sqrt(variance + epsilon)

    return gamma * x_norm + beta



# x = np.array([[2, 4, 6]])
# fx = np.array([[1, -1, 2]])

# print(residual_add(x, fx))
# assert np.array_equal(residual_add(x, fx), np.array([[3, 3, 8]])), "Error"

# Post-LN
# post_output = layer_norm(
#     residual_add(x, attention_fn(x))
# )

# Pre-LN
# pre_output = residual_add(
#     x,
#     attention_fn(layer_norm(x))
# )