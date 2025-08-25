import os
import random
import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt
from utilities import build_segformer


def load_model_with_weights(model_builder, input_shape, weights_path=None):
    """Build model and optionally load weights."""
    model = model_builder(input_shape=input_shape)
    if weights_path and os.path.exists(weights_path):
        model.load_weights(weights_path)
        print(f"✅ Loaded weights from {weights_path}")
    else:
        print("Weights file missing")
    return model


def get_model_input_size(model):
    """Return expected input size (height, width, channels)."""
    input_shape = model.input_shape
    # model.input_shape is (None, H, W, C)
    return input_shape[1], input_shape[2], input_shape[3]


def visualize_predictions(model, image_dir, num_classes, max_images=5, threshold=0.5):
    """Overlay predictions from segmentation model on input images."""
    target_h, target_w, _ = get_model_input_size(model)

    image_files = [
        os.path.join(image_dir, f) for f in os.listdir(image_dir)
        if f.lower().endswith((".png", ".jpg", ".jpeg"))
    ]
    random.shuffle(image_files)
    image_files = image_files[:max_images]

    if not image_files:
        print("⚠️ No images found in directory:", image_dir)
        return

    for img_path in image_files:
        # Load original image
        img = tf.keras.utils.load_img(img_path)
        img_arr = tf.keras.utils.img_to_array(img)

        print(img_path)

        # Resize for model input
        img_resized = tf.image.resize(img_arr, (target_h, target_w))
        inp = np.expand_dims(img_resized / 255.0, axis=0)

        # Predict
        pred = model.predict(inp)[0]  # (H, W, num_classes)
        pred_mask = (pred[..., 0] > threshold).astype(np.uint8)

        # Resize mask back to original image size for visualization
        pred_mask_resized = tf.image.resize(
            pred_mask[..., np.newaxis],
            (img_arr.shape[0], img_arr.shape[1]),
            method="nearest"
        ).numpy().squeeze()

        # Visualization
        plt.figure(figsize=(12, 6))

        plt.subplot(1, 3, 1)
        plt.title("Input Image")
        plt.imshow(img_arr.astype("uint8"))
        plt.axis("off")

        plt.subplot(1, 3, 2)
        plt.title("Prediction Mask")
        plt.imshow(pred_mask_resized, cmap="gray" if num_classes == 1 else "jet")
        plt.axis("off")

        plt.subplot(1, 3, 3)
        plt.title("Overlay")
        plt.imshow(img_arr.astype("uint8"))
        plt.imshow(pred_mask_resized, cmap="jet", alpha=0.5)
        plt.axis("off")

        plt.tight_layout()
        plt.show()


if __name__ == "__main__":

    # Load model + weights
    model = load_model_with_weights(
        build_segformer,
        input_shape=(256, 512, 3),
        weights_path="trained_models/best_val_loss.weights.h5"
    )

    # Run visualization
    visualize_predictions(model, image_dir="data_road/training/image_2", num_classes=2, max_images=5)
