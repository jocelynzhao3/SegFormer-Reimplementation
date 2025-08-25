"""
Process the KITTI road segmentation dataset
"""

import tensorflow as tf
import os

AUTOTUNE = tf.data.AUTOTUNE

def preprocess(img, mask, target_hw=(256, 512)):
    # Split channels before resizing
    r, g, b = tf.split(mask, 3, axis=-1)

    # Binarize road from background
    road = tf.logical_and(tf.equal(r, 255), tf.equal(g, 0))
    road = tf.logical_and(road, tf.equal(b, 255))
    label = tf.cast(road, tf.float32)

    # Resize after binarization
    img = tf.image.resize(img, target_hw)
    mask = tf.image.resize(label, target_hw, method='nearest')
    img = tf.cast(img, tf.float32) / 255.0
    return img, mask


def parse_image_mask(img_file, mask_file):
    img = tf.io.read_file(img_file)
    img = tf.image.decode_png(img, channels=3)      # keep RGB

    mask = tf.io.read_file(mask_file)
    mask = tf.image.decode_png(mask, channels=3)    # RGB for color checks
    return img, mask


def make_dataset(img_dir, mask_dir, file_list, batch_size=32, shuffle=True):
    img_paths = [os.path.join(img_dir, f) for f in file_list]
    mask_paths = []
    for f in file_list:
        parts = f.split("_")
        mask_name = parts[0] + "_road_" + parts[1]  # "um_road_000000.png"
        mask_paths.append(os.path.join(mask_dir, mask_name))

    ds = tf.data.Dataset.from_tensor_slices((img_paths, mask_paths))
    ds = ds.map(lambda x, y: parse_image_mask(x, y), num_parallel_calls=AUTOTUNE)
    ds = ds.map(lambda x, y: preprocess(x, y), num_parallel_calls=AUTOTUNE)
    if shuffle:
        ds = ds.shuffle(128, reshuffle_each_iteration=True)
    ds = ds.batch(batch_size, drop_remainder=False)
    ds = ds.prefetch(AUTOTUNE)
    return ds


def augment(img, mask):
    # Flip horizontally
    if tf.random.uniform(()) > 0.7:
        img = tf.image.flip_left_right(img)
        mask = tf.image.flip_left_right(mask)

    # Random brightness
    if tf.random.uniform(()) > 0.6:
        img = tf.image.random_brightness(img, max_delta=0.2)  # [-0.2, 0.2]

    # Random contrast
    if tf.random.uniform(()) > 0.5:
        img = tf.image.random_contrast(img, lower=0.8, upper=1.2)

    # Random saturation
    if tf.random.uniform(()) > 0.7:
        img = tf.image.random_saturation(img, lower=0.8, upper=1.2)

    # Random hue shift
    if tf.random.uniform(()) > 0.9:
        img = tf.image.random_hue(img, max_delta=0.05)

    # Add small Gaussian noise
    if tf.random.uniform(()) > 0.8:
        noise = tf.random.normal(shape=tf.shape(img), mean=0.0, stddev=0.02, dtype=img.dtype)
        img = tf.clip_by_value(img + noise, 0.0, 1.0)

    return img, mask
