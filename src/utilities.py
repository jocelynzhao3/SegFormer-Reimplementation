"""
Utility functions and configuration info
"""
from typing import List
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from model import OverlapPatchEmbed, TransformerBlock

CONFIGS = {
    'b0': {
        'embed_dims': [32, 64, 160, 256],
        'depths': [2, 2, 2, 2],
        'num_heads': [1, 2, 5, 8],
        'sr_ratios': [8, 4, 2, 1],  # lighter than [64, 16, 4, 1]
    },
    'tiny': {
        'embed_dims': [24, 48, 96, 192],
        'depths': [1, 1, 2, 1],
        'num_heads': [1, 2, 3, 6],
        'sr_ratios': [8, 4, 2, 1],
    }
}

def mit_encoder(x, embed_dims: List[int], depths: List[int], num_heads: List[int], sr_ratios: List[int]):
    features = []

    # Stage 1
    x = OverlapPatchEmbed(embed_dims[0], kernel_size=7, stride=4, padding='same', name='overlap_1')(x)
    for i in range(depths[0]):
        x = TransformerBlock(embed_dims[0], num_heads[0], mlp_ratio=4.0, sr_ratio=sr_ratios[0], name=f'stage1_block{i+1}')(x)
    features.append(x)

    # Stage 2
    x = OverlapPatchEmbed(embed_dims[1], kernel_size=3, stride=2, padding='same', name='overlap_2')(x)
    for i in range(depths[1]):
        x = TransformerBlock(embed_dims[1], num_heads[1], mlp_ratio=4.0, sr_ratio=sr_ratios[1], name=f'stage2_block{i+1}')(x)
    features.append(x)

    # Stage 3
    x = OverlapPatchEmbed(embed_dims[2], kernel_size=3, stride=2, padding='same', name='overlap_3')(x)
    for i in range(depths[2]):
        x = TransformerBlock(embed_dims[2], num_heads[2], mlp_ratio=4.0, sr_ratio=sr_ratios[2], name=f'stage3_block{i+1}')(x)
    features.append(x)

    # Stage 4
    x = OverlapPatchEmbed(embed_dims[3], kernel_size=3, stride=2, padding='same', name='overlap_4')(x)
    for i in range(depths[3]):
        x = TransformerBlock(embed_dims[3], num_heads[3], mlp_ratio=4.0, sr_ratio=sr_ratios[3], name=f'stage4_block{i+1}')(x)
    features.append(x)

    return features  # [F1, F2, F3, F4]

def decoder_all_mlp(features: List[layers.Layer], num_classes: int, decoder_dim: int = 256):
    """
    Keras-compatible SegFormer decoder: upsamples all features to match the first feature map.
    """
    # step 1
    unified = []
    for i, f in enumerate(features):
        u = layers.Conv2D(decoder_dim, 1, padding='valid', name=f'unify_{i+1}')(f)
        unified.append(u)

    # step 2
    h_fourth, w_fourth = tf.keras.backend.int_shape(unified[0])[1:3]
    upsampled = []
    for i, u in enumerate(unified):
        u_H, u_W = tf.keras.backend.int_shape(u)[1:3]
        scale_H = h_fourth // u_H
        scale_W = w_fourth // u_W
        upsampled.append(layers.UpSampling2D(size=(scale_H, scale_W),interpolation='bilinear', name=f'upsample_{i+1}')(u))
    # check: upsampled to H/4, W/4

    # 3) concat + fuse cheaper
    x = layers.Concatenate(axis=-1)(upsampled)
    x = layers.Conv2D(decoder_dim, 1, padding='valid', name='fuse_proj')(x)
    x = layers.Activation('gelu')(x)

    # 4) logits
    logits = layers.Conv2D(num_classes, 1, padding='same')(x)
    return logits


def build_segformer(input_shape=(256, 512, 3), variant: str = 'b0') -> keras.Model:
    cfg = CONFIGS[variant]
    H, W = input_shape[:2]
    inputs = keras.Input(shape=input_shape)

    features = mit_encoder(inputs, cfg['embed_dims'], cfg['depths'], cfg['num_heads'], cfg['sr_ratios'])
    logits = decoder_all_mlp(features, num_classes=1, decoder_dim=256) # one channel with P(road)

    logits = layers.Resizing(H, W, interpolation="bilinear", name="upsample_full")(logits)
    outputs = layers.Activation("sigmoid", dtype="float32", name="predictions")(logits) # None, 256, 512, 1
    return keras.Model(inputs, outputs, name=f'segformer_{variant}')
