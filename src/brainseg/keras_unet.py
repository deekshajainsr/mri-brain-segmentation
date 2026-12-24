"""TensorFlow/Keras version of the U-Net, for comparison with PyTorch.

    pip install -e ".[keras]"
    python -m brainseg.keras_unet --data data/kaggle_3m --fold 0
"""
import argparse
from pathlib import Path

import numpy as np
import tensorflow as tf
import torch
from tensorflow import keras
from tensorflow.keras import layers

from .data import list_patients, load_arrays, load_patient, split_patients
from .metrics import dice_score


def block(x, ch):
    for _ in range(2):
        x = layers.Conv2D(ch, 3, padding="same", use_bias=False)(x)
        x = layers.ReLU()(layers.BatchNormalization()(x))
    return x


def build_unet(size=128, width=16, depth=4):
    inputs = keras.Input((size, size, 3))
    x, skips = inputs, []
    for i in range(depth):
        x = block(x, width * 2**i)
        skips.append(x)
        x = layers.MaxPooling2D()(x)
    x = block(x, width * 2**depth)
    for i in reversed(range(depth)):
        x = layers.Conv2DTranspose(width * 2**i, 2, strides=2)(x)
        x = block(layers.Concatenate()([x, skips[i]]), width * 2**i)
    return keras.Model(inputs, layers.Conv2D(1, 1, activation="sigmoid")(x))


def loss_fn(y, p):
    y = tf.cast(y, p.dtype)
    dice = (2 * tf.reduce_sum(y * p) + 1) / (tf.reduce_sum(y) + tf.reduce_sum(p) + 1)
    return 1 - dice + tf.reduce_mean(keras.losses.binary_crossentropy(y, p))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", required=True)
    p.add_argument("--fold", type=int, default=0)
    p.add_argument("--folds", type=int, default=5)
    p.add_argument("--epochs", type=int, default=40)
    p.add_argument("--size", type=int, default=128)
    p.add_argument("--out", default="runs")
    a = p.parse_args()
    keras.utils.set_random_seed(42)
    train_ids, val_ids, _ = split_patients(list_patients(a.data), a.folds, a.fold)
    x, y = load_arrays(a.data, train_ids, a.size)
    vx, vy = load_arrays(a.data, val_ids, a.size)
    model = build_unet(a.size)
    model.compile(optimizer=keras.optimizers.Adam(1e-3), loss=loss_fn)
    model.fit(x, y[..., None], validation_data=(vx, vy[..., None]), epochs=a.epochs, batch_size=16,
              callbacks=[keras.callbacks.EarlyStopping(patience=10, restore_best_weights=True)], verbose=2)
    scores = []
    for patient in val_ids:
        images, masks = load_patient(a.data, patient, a.size)
        pred = model.predict(images, verbose=0)[..., 0] > 0.5
        scores.append(dice_score(torch.from_numpy(pred), torch.from_numpy(masks)))
    Path(a.out).mkdir(parents=True, exist_ok=True)
    model.save(Path(a.out) / f"keras_unet_fold{a.fold}.keras")
    print(f"Keras U-Net val Dice: {np.mean(scores):.4f}")


if __name__ == "__main__":
    main()
