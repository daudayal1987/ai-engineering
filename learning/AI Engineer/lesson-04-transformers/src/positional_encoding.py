
import numpy as np


def positional_encoding(seq_len, d_model):
    """
    Generate sinusoidal positional encoding.

    Args:
        seq_len: Number of tokens
        d_model: Embedding dimension

    Returns:
        Positional encoding matrix of shape (seq_len, d_model)
    """

    # TODO 1:
    # Create an array of positions from 0 to seq_len - 1.
    # Shape: (seq_len, 1) so it broadcasts cleanly across columns
    positions = np.arange(seq_len)[:, np.newaxis]

    # TODO 2:
    # Create an array of dimension indices.
    # Shape: (1, d_model) so it broadcasts cleanly across rows
    dimensions = np.arange(d_model)[np.newaxis, :]

    # TODO 3:
    # Calculate the angle rates.
    #
    # Formula:
    # 1 / (10000 ** (2 * floor(i / 2) / d_model))
    angle_rates = 1 / np.power(10000, 2 * (dimensions//2) / np.float32(d_model))
    # print("angle rates", angle_rates)

    # TODO 4:
    # Calculate position angles.
    #
    # Shape should be (seq_len, d_model).
    # Shape: (seq_len, 1) * (1, d_model) -> (seq_len, d_model)
    angles = positions * angle_rates
    # print("angles", angles)

    # TODO 5:
    # Create an empty positional encoding matrix.
    encoding = np.zeros((seq_len, d_model))

    # TODO 6:
    # Apply sine to even dimensions.
    # Apply cosine to odd dimensions.
    encoding[:, 0::2] = np.sin(angles[:, 0::2])
    encoding[:, 1::2] = np.cos(angles[:, 1::2])

    return encoding


def add_positional_encoding(embeddings, encoding):
    """
    Add positional encoding to token embeddings.
    """
    if embeddings.shape != encoding.shape:
        raise ValueError("Shapes of embedding and encoding must be equal")

    # TODO 7:
    # Add embeddings and positional encoding.
    return embeddings + encoding


if __name__ == "__main__":

    seq_len = 5
    d_model = 8

    encoding = positional_encoding(seq_len, d_model)

    print("Positional Encoding:")
    print(encoding)

    print("\nShape:")
    print(encoding.shape)

    print("\nFirst position:")
    print(encoding[0])

    print("\nSecond position:")
    print(encoding[1])
