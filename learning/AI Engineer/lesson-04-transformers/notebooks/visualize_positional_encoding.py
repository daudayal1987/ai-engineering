
import numpy as np
import matplotlib.pyplot as plt

from src.positional_encoding import positional_encoding


seq_len = 50
d_model = 64

encoding = positional_encoding(seq_len, d_model)

plt.figure(figsize=(14, 6))

plt.imshow(
    encoding,
    aspect="auto",
    cmap="viridis"
)

plt.colorbar(label="Encoding value")

plt.xlabel("Embedding dimension")
plt.ylabel("Token position")

plt.title("Sinusoidal Positional Encoding")

plt.tight_layout()

plt.savefig("outputs/positional_encoding.png")

plt.show()
