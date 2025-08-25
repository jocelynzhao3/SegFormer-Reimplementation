import os
from tensorflow import keras
import train, dataset, utilities
from visualize import load_model_with_weights


if __name__ == "__main__":
    model = load_model_with_weights(
        utilities.build_segformer,
        input_shape=(256, 512, 3),
        weights_path="trained_models/best_val_loss.weights.h5"
    )

    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=1e-4),
        loss=train.combo_loss,
        metrics=[train.MeanIoUFromSigmoid(num_classes=2)]
    )

    DATASET_DIR = "data_road"
    TRAIN_IMG_DIR = os.path.join(DATASET_DIR, "training", "image_2")
    TRAIN_MASK_DIR = os.path.join(DATASET_DIR, "training", "gt_image_2")

    image_files = sorted([f for f in os.listdir(TRAIN_IMG_DIR) if f.endswith(".png")])

    # splits
    n = len(image_files)
    train_size = int(0.8 * n)
    val_size = int(0.1 * n)

    test_files = image_files[train_size + val_size:]
    test_ds = dataset.make_dataset(TRAIN_IMG_DIR, TRAIN_MASK_DIR, test_files,  batch_size=4, shuffle=False)

    results = model.evaluate(test_ds)
    print(f'Test loss: {results[0]}; Test mIoU: {results[1]}')
