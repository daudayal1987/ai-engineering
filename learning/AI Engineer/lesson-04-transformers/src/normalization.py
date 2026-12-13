import numpy as np

def residual_add(x, sublayer_output):
    # TODO 1: Check that both shapes match.
    # TODO 2: Raise ValueError if they don't.
    if x.shape != sublayer_output.shape:
        raise ValueError("Shape for both X and sublayer_output must be same")
    # TODO 3: Return the element-wise sum.
    return x + sublayer_output

x = np.array([[2, 4, 6]])
fx = np.array([[1, -1, 2]])

print(residual_add(x, fx))
assert np.array_equal(residual_add(x, fx), np.array([[3, 3, 8]])), "Error"