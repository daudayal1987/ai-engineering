import numpy as np

from src.positional_encoding import positional_encoding, add_positional_encoding
from src.multi_head_attention import multi_head_attention
from src.feed_forward import FeedForwardNetwork
from src.normalization import residual_add, layer_norm

def transformer_encoder_block(
    embeddings,
    num_heads,
    d_ff,
    seed=42
):
    sequence_length, d_model = embeddings.shape

    # STEP 1: Generate positional encoding.
    # TODO
    PE = positional_encoding(seq_len=sequence_length, d_model=d_model)

    # STEP 2: Add positional encoding to embeddings.
    # TODO
    X = add_positional_encoding(embeddings=embeddings, encoding=PE)

    # STEP 3: Run multi-head self-attention.
    # TODO
    A, attention_weights = multi_head_attention(X=X, num_heads=num_heads, seed=seed)

    # STEP 4: Apply residual addition and LayerNorm.
    # TODO
    X1 = layer_norm(x=residual_add(x=X, sublayer_output=A), gamma=None, beta=None, epsilon=1e-5)

    # STEP 5: Create and run the FeedForwardNetwork.
    # TODO
    ffn = FeedForwardNetwork(d_model=d_model, d_ff=d_ff, seed=seed)
    F = ffn.forward(X1)

    # STEP 6: Apply the second residual addition and LayerNorm.
    # TODO
    output = layer_norm(x=residual_add(x=X1, sublayer_output=F))

    # STEP 7: Return final output and attention weights.
    # TODO
    return output, attention_weights