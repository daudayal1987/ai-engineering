import numpy as np

vector = np.array([3, 4])

# TODO1: Calculate the magnitude of the vector manually.
# Formula: sqrt(sum of squared components)
squared_components = np.sum(vector ** 2)
magnitude_manual = np.sqrt(squared_components)

# TODO2: Calculate the magnitude using NumPy's
# np.linalg.norm().
magnitude_numpy = np.linalg.norm(vector)

# TODO3: Print both results.
print("Magnitude (manual calculation):", magnitude_manual)
print("Magnitude (NumPy calculation):", magnitude_numpy)

# TODO4: Add an assertion to verify that
# both methods return 5.0.
assert magnitude_manual == 5.0, "Manual calculation is incorrect."
assert magnitude_numpy == 5.0, "NumPy calculation is incorrect."

assert np.isclose(magnitude_manual, 5.0)
assert np.isclose(magnitude_numpy, 5.0)
print("All assertions passed successfully! The vector magnitudes are correct.")



# TODO5: Normalize the original vector manually.
# Divide each component by the vector's magnitude.
normalized_vector = vector / magnitude_numpy

# TODO6: Calculate the magnitude of the normalized vector.
normalized_magnitude = np.linalg.norm(normalized_vector)

# TODO7: Print the normalized vector and its magnitude.
print("Normalized Vector:", normalized_vector)
print("Magnitude of Normalized Vector:", normalized_magnitude)

# TODO8: Assert that the normalized vector has
# a magnitude approximately equal to 1.0.
assert np.isclose(normalized_magnitude, 1.0), "Normalized vector magnitude is not 1.0."

# TODO9: Verify that the normalized vector
# has the same shape as the original vector.
assert normalized_vector.shape == vector.shape, "Normalized vector shape does not match original vector shape."


# TODO10: Create another vector [6, 8].
# Normalize it and verify that its normalized
# vector matches the normalized [3, 4] vector.
scaled_vector = np.array([6, 8])

# Your implementation here
scaled_normalized_vector = scaled_vector / np.linalg.norm(scaled_vector)

print("Original vector:", vector, ": Normalized vector:", normalized_vector)
print("Scaled vector:", scaled_vector, ": Normalized vector:", scaled_normalized_vector)


# Your assertion here
assert np.allclose(scaled_normalized_vector, normalized_vector), "Normalized vectors do not match."
print("All assertions passed successfully! The vector magnitudes are correct.")



# TODO11: Create vectors A and B.
A = np.array([1, 2, 3])
B = np.array([4, 5, 6])

# TODO12: Calculate the dot product manually.
# Multiply corresponding components and sum the results.
dot_product_manual = np.sum(A * B)

# TODO13: Calculate the dot product using np.dot().
dot_product_numpy = np.dot(A, B)
print("Dot product result shape:", np.shape(dot_product_numpy))

# TODO14: Print both results and their shapes.
print("Dot Product (manual calculation):", dot_product_manual)
print("Dot Product (NumPy calculation):", dot_product_numpy)
print("Shape of A:", A.shape)
print("Shape of B:", B.shape)

# TODO15: Assert that both results equal 32.
assert dot_product_manual == 32, "Manual dot product calculation is incorrect."
assert dot_product_numpy == 32, "NumPy dot product calculation is incorrect."

# TODO16: Calculate A dot A.
# Verify that it equals the squared magnitude of A.
A_dot_A = np.dot(A, A)
squared_magnitude_A = np.linalg.norm(A) ** 2
assert np.isclose(A_dot_A, squared_magnitude_A), "A dot A does not equal the squared magnitude of A."
