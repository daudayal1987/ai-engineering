
import numpy as np


class FeedForwardNetwork:

    def __init__(self, d_model, d_ff, seed=42):

        self.d_model = d_model
        self.d_ff = d_ff

        rng = np.random.default_rng(seed)

        # TODO 1:
        # Initialize W1 with shape (d_model, d_ff).
        self.W1 = rng.normal(loc=0.0, scale=1.0/np.sqrt(d_model), size=(d_model, d_ff))

        # TODO 2:
        # Initialize b1 with shape (d_ff,).
        self.b1 = np.zeros(d_ff)

        # TODO 3:
        # Initialize W2 with shape (d_ff, d_model).
        self.W2 = rng.normal(loc=0.0, scale=1.0/np.sqrt(d_ff), size=(d_ff, d_model))

        # TODO 4:
        # Initialize b2 with shape (d_model,).
        self.b2 = np.zeros(d_model)

    def relu(self, x):
        # TODO 5:
        # Implement ReLU.
        return np.maximum(0, x)

    def forward(self, X):
        """
        X shape: (sequence_length, d_model)

        Returns:
            Output shape: (sequence_length, d_model)
        """

        # TODO 6:
        # First linear transformation.
        hidden = X @ self.W1 + self.b1

        # TODO 7:
        # Apply ReLU.
        activated = self.relu(hidden)

        # TODO 8:
        # Second linear transformation.
        output = activated @ self.W2 + self.b2

        return output


if __name__ == "__main__":

    X = np.random.default_rng(10).normal(size=(4, 8))

    ffn = FeedForwardNetwork(
        d_model=8,
        d_ff=32
    )

    output = ffn.forward(X)

    print("Input shape:", X.shape)
    print("Output shape:", output.shape)
    print("\nOutput:")
    print(output)
