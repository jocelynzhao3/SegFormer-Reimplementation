"""
Training and loss metrics
"""

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import mixed_precision
from tensorflow.keras.callbacks import ModelCheckpoint
import os
import pickle

from dataset import make_dataset, augment
from utilities import build_segformer


def weighted_bce(y_true, y_pred, pos_weight=10.0):
    bce = tf.keras.losses.binary_crossentropy(y_true, y_pred)
    bce = tf.expand_dims(bce, axis=-1)
    weights = 1.0 + (pos_weight - 1.0) * y_true
    return tf.reduce_mean(bce * weights)


def dice_loss(y_true, y_pred, smooth=1e-6):
    y_true_f = tf.reshape(y_true, [-1])
    y_pred_f = tf.reshape(y_pred, [-1])
    intersection = tf.reduce_sum(y_true_f * y_pred_f)
    return 1 - (2. * intersection + smooth) / (tf.reduce_sum(y_true_f) + tf.reduce_sum(y_pred_f) + smooth)

def combo_loss(y_true, y_pred):
    y_true = tf.cast(y_true, tf.float32)
    y_pred = tf.cast(y_pred, tf.float32)
    return weighted_bce(y_true, y_pred, pos_weight=5.0) * 0.5 + dice_loss(y_true, y_pred) * 0.5


class MeanIoUFromSigmoid(keras.metrics.Metric):
    def __init__(self, num_classes=2, name="miou", **kwargs):
        super().__init__(name=name, **kwargs)
        self.num_classes = num_classes
        self.miou = keras.metrics.MeanIoU(num_classes=num_classes)

    def update_state(self, y_true, y_pred, sample_weight=None):
        y_pred_bin = tf.cast(y_pred > 0.5, tf.int32)
        y_true = tf.cast(y_true, tf.int32)
        self.miou.update_state(y_true, y_pred_bin)

    def result(self):
        return self.miou.result()

    def reset_states(self):
        self.miou.reset_states()

def main():
    mixed_precision.set_global_policy("mixed_float16")
    tf.device('/device:GPU:0')
    DATASET_DIR   = "data_road"
    TRAIN_IMG_DIR = os.path.join(DATASET_DIR, "training", "image_2")
    TRAIN_MASK_DIR= os.path.join(DATASET_DIR, "training", "gt_image_2")

    image_files = sorted([f for f in os.listdir(TRAIN_IMG_DIR) if f.endswith(".png")])

    # splits
    n = len(image_files)
    print(n)
    train_size = int(0.8 * n)
    val_size   = int(0.1 * n)

    train_files = image_files[:train_size]
    val_files   = image_files[train_size:train_size + val_size]
    test_files  = image_files[train_size + val_size:]

    train_ds = make_dataset(TRAIN_IMG_DIR, TRAIN_MASK_DIR, train_files, shuffle=True)
    val_ds   = make_dataset(TRAIN_IMG_DIR, TRAIN_MASK_DIR, val_files,   batch_size=4, shuffle=False).cache()
    test_ds  = make_dataset(TRAIN_IMG_DIR, TRAIN_MASK_DIR, test_files,  batch_size=4, shuffle=False)


    model = build_segformer()
    model.summary()

    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=1e-4),
        loss=combo_loss,
        metrics=[MeanIoUFromSigmoid(num_classes=2)]
    )

    print(">>> Full training")

    checkpoint1 = ModelCheckpoint(
        "best_training_miou.weights.h5", monitor="val_miou",
        mode="max", save_best_only=True, verbose=1,
        save_weights_only=True,
    )

    checkpoint2 = ModelCheckpoint(
        "best_training_loss.weights.h5", monitor="val_loss",
        mode="min", save_best_only=True, verbose=1,
        save_weights_only=True,
    )

    AUTOTUNE = tf.data.AUTOTUNE

    train_ds = (train_ds
        .cache() # keep in memory
        .shuffle(buffer_size=1000, reshuffle_each_iteration=True)
        .map(augment, num_parallel_calls=AUTOTUNE)
        .repeat() # for training loop
    )
    history = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=100,
        steps_per_epoch=50,
        callbacks=[checkpoint1, checkpoint2]
    )

    model.save_weights("road_seg_training.weights.h5")
    with open("history_final.pkl", "wb") as f:
        pickle.dump(history.history, f)

    print(">>> Test eval")
    print(model.evaluate(test_ds)) # prediction mask is always solid


if __name__ == "__main__":
    main()
