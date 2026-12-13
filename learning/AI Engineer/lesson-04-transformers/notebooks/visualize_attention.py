import numpy as np
import matplotlib.pyplot as plt

from src.multi_head_attention import multi_head_attention

X = np.random.default_rng(10).normal(size=(4, 8))

output, weights = multi_head_attention(X, 2)

fig, axes = plt.subplots(1, 2, figsize=(12, 5))

for i, attention in enumerate(weights):

    axes[i].imshow(attention, cmap="viridis")

    axes[i].set_title(f"Attention Head {i + 1}")

    axes[i].set_xlabel("Key position")
    axes[i].set_ylabel("Query position")

    axes[i].set_xticks(range(4))
    axes[i].set_yticks(range(4))

    fig.colorbar(
        axes[i].images[0],
        ax=axes[i]
    )

plt.tight_layout()

plt.savefig("outputs/multi_head_attention.png")

plt.show()