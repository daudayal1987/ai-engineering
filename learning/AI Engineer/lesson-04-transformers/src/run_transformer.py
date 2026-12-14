import numpy as np

from src.transformer_block import transformer_encoder_block

rng = np.random.default_rng(42)

embeddings = rng.normal(size=(4, 8))

output, attention_weights = transformer_encoder_block(
    embeddings=embeddings,
    num_heads=2,
    d_ff=32,
    seed=42
)

print("Input shape:", embeddings.shape)
print("Output shape:", output.shape)

print("Number of attention heads:", len(attention_weights))

for i, weights in enumerate(attention_weights):
    print(f"Head {i + 1} attention shape:", weights.shape)

print("Output:")
print(output)