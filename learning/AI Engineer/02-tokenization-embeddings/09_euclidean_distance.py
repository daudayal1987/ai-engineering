import numpy as np

A = np.array([1, 2])
B = np.array([4, 6])

# TODO27: Calculate Euclidean distance manually.
# Subtract corresponding components, square the
# differences, sum them, and take the square root.
euclidean_distance_manual = np.sqrt( np.sum( (B-A) ** 2 ) )


# TODO28: Calculate Euclidean distance using
# np.linalg.norm(A - B).
euclidean_distance_np = np.linalg.norm( A - B )

# TODO29: Print both results.
print(f"Euclidian distance manual: {euclidean_distance_manual}")
print(f"Euclidian distance numpy: {euclidean_distance_np}")

# TODO30: Assert that both results equal 5.0.
assert np.isclose(euclidean_distance_manual, 5)
assert np.isclose(euclidean_distance_np, 5)


def euclidean_distance(A, B):
    # TODO34: Verify that both inputs are 1D vectors.
    if A.ndim != 1 or B.ndim != 1:
        raise ValueError("Both inputs must be 1D vectors.")

    # TODO35: Verify that both vectors have the same shape.
    # Raise ValueError with a meaningful message if not.
    if A.shape != B.shape:
        raise ValueError("Both vectors must have the same shape.")

    # TODO36: Calculate and return Euclidean distance.
    return np.sqrt(np.sum( (A-B) ** 2 ))

# TODO31: Test the distance between identical vectors.
# Expected: 0.
assert np.isclose(euclidean_distance(np.array([1, 2]), np.array([1, 2])), 0)

# TODO32: Multiply both original vectors by 2.
# Calculate their new distance and verify it equals 10.
assert np.isclose(euclidean_distance(A*2, B*2), 10)

# TODO33: Test vectors with different dimensions.
# Your implementation should raise ValueError
# rather than silently calculating an invalid distance.
try:
    euclidean_distance(np.array([1, 2]), np.array([1, 2, 3]))
except ValueError as e:
    print("Caught expected ValueError for vectors of different dimensions:", e)



# Test 1: Valid vectors
assert np.isclose(
    euclidean_distance(np.array([1, 2]), np.array([4, 6])),
    5.0
)

# Test 2: Different dimensions
try:
    euclidean_distance(np.array([1, 2]), np.array([1, 2, 3]))
    raise AssertionError("Expected ValueError was not raised")
except ValueError:
    print("Different dimensions: handled correctly")

# Test 3: Two-dimensional arrays
try:
    euclidean_distance(np.array([[1, 2]]), np.array([[3, 4]]))
    raise AssertionError("Expected ValueError was not raised")
except ValueError:
    print("2D arrays: handled correctly")
