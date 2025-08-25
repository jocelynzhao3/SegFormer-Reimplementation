"""
Model components to build Lightweight SegFormer
"""

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

class OverlapPatchEmbed(layers.Layer):
    """Overlapping patch embedding via Conv2D.
    Args:
        embed_dim: output channels (C_i)
        kernel_size: K
        stride: S
        padding: P
    Returns:
        feature map of shape (B, H', W', C_i)
    """
    def __init__(self, embed_dim: int, kernel_size: int, stride: int, padding: int, **kwargs):
        super().__init__(**kwargs)
        self.proj = layers.Conv2D(embed_dim, kernel_size=kernel_size, strides=stride, padding='same')
        self.norm = layers.LayerNormalization(epsilon=1e-6) # shape stays the same, normalize values

    def call(self, x):
        x = self.proj(x)
        x = self.norm(x)
        return x


class MultiHeadSelfAttention(layers.Layer):
    def __init__(self, dim: int, num_heads: int, sr_ratio: int = 1, dropout: float = 0.0, **kwargs):
        super().__init__(**kwargs)
        assert dim % num_heads == 0, "dim must be divisible by num_heads"
        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.scale = self.head_dim ** -0.5

        self.q = layers.Dense(dim)
        self.kv = layers.Dense(dim * 2)
        self.proj = layers.Dense(dim)
        self.dropout = layers.Dropout(dropout)

        if sr_ratio > 1:
            self.sr = layers.Conv2D(dim, kernel_size=sr_ratio, strides=sr_ratio, padding='same')
            self.sr_norm = layers.LayerNormalization(epsilon=1e-6)
        else:
            self.sr = None

    def call(self, x, training=False):
        # x: (B, H, W, C)
        B, H, W, C = tf.unstack(tf.shape(x))

        # Queries
        q = self.q(x)  # (B, H, W, C)
        q = tf.reshape(q, (B, H * W, self.num_heads, self.head_dim))
        q = tf.transpose(q, perm=[0, 2, 1, 3])  # (B, heads, N, head_dim)

        # Keys/Values from spatially reduced map
        if self.sr is not None:
            x_reduced = self.sr(x)
            x_reduced = self.sr_norm(x_reduced)
        else:
            x_reduced = x

        height_reduced, width_reduced = x_reduced.shape[1], x_reduced.shape[2]
        kv = self.kv(x_reduced)
        kv = tf.reshape(kv, (-1, height_reduced * width_reduced, 2, self.num_heads, self.head_dim))
        kv = tf.transpose(kv, perm=[2, 0, 3, 1, 4])  # (2, B, heads, Nr, head_dim)
        k, v = kv[0], kv[1]

        attn = tf.matmul(q, k, transpose_b=True) * self.scale  # (B, heads, N, Nr)
        attn = tf.nn.softmax(attn, axis=-1)
        attn = self.dropout(attn, training=training)

        out = tf.matmul(attn, v)  # (B, heads, N, head_dim)
        out = tf.transpose(out, perm=[0, 2, 1, 3])
        out = tf.reshape(out, (B, H * W, self.dim))
        out = self.proj(out)
        out = self.dropout(out, training=training)
        out = tf.reshape(out, (-1, H, W, self.dim))
        return out


class MixFFN(layers.Layer):
    """
    - Expand channels (dim -> mlp_hidden)
    - Depthwise conv for positional encoding
    - Project back to original dim (mlp_hidden -> dim)
    """
    def __init__(self, dim: int, mlp_ratio: float = 4.0, **kwargs):
        super().__init__(**kwargs)
        hidden_dim = int(dim * mlp_ratio)

        self.conv1 = layers.Conv2D(hidden_dim, kernel_size=1, padding='valid')   # expand
        self.dw_conv = layers.DepthwiseConv2D(kernel_size=3, padding='same')     # spatial mixing
        self.act = layers.Activation('gelu')
        self.conv2 = layers.Conv2D(dim, kernel_size=1, padding='valid')          # project back

    def call(self, x):
        original = x
        x = self.conv1(x)
        x = self.dw_conv(x)
        x = self.act(x)
        x = self.conv2(x)
        return x + original

class TransformerBlock(layers.Layer):
    """
    link together MultiHeadSelfAttention and MixFFN
    input dimensions = output dimensions
    """
    def __init__(self, dim: int, num_heads: int, mlp_ratio: float = 4.0, sr_ratio: int = 1, drop: float = 0.0, **kwargs):
        super().__init__(**kwargs)
        self.norm1 = layers.LayerNormalization(epsilon=1e-6)
        self.attn = MultiHeadSelfAttention(dim, num_heads, sr_ratio=sr_ratio, dropout=drop)
        self.drop_path = layers.Dropout(drop)
        self.norm2 = layers.LayerNormalization(epsilon=1e-6)
        self.mlp = MixFFN(dim, mlp_ratio=mlp_ratio)

    def call(self, x):
        x = self.norm1(x)
        x = self.attn(x)
        x = self.norm2(x)
        x = self.mlp(x)
        return x
