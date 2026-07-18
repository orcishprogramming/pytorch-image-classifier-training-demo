"""Build the included Keras model from the ten curated cartoon images.

The submitted prediction program does not need this file.  It is included so
the small demonstration model can be reproduced without uploading data.
"""

from pathlib import Path

import numpy as np
import tensorflow as tf
from PIL import Image

ROOT = Path(__file__).resolve().parent
IMAGE_SIZE = (224, 224)
CLASSES = ("Cats", "Dogs")


def load_images():
    images, labels = [], []
    for class_index, folder in enumerate(("cats", "dogs")):
        for path in sorted((ROOT / "dataset" / folder).glob("*.png")):
            image = Image.open(path).convert("RGB").resize(IMAGE_SIZE)
            images.append(np.asarray(image, dtype=np.float32))
            labels.append(class_index)
    return np.asarray(images), np.asarray(labels)


tf.keras.utils.set_random_seed(7)
x, y = load_images()

augmentation = tf.keras.Sequential(
    [
        tf.keras.layers.RandomFlip("horizontal"),
        tf.keras.layers.RandomRotation(0.08),
        tf.keras.layers.RandomZoom(0.1),
    ],
    name="augmentation",
)

base = tf.keras.applications.MobileNetV2(
    input_shape=(*IMAGE_SIZE, 3), include_top=False, weights="imagenet"
)
base.trainable = False

inputs = tf.keras.Input(shape=(*IMAGE_SIZE, 3))
z = augmentation(inputs)
z = tf.keras.applications.mobilenet_v2.preprocess_input(z)
z = base(z, training=False)
z = tf.keras.layers.GlobalAveragePooling2D()(z)
z = tf.keras.layers.Dropout(0.2)(z)
outputs = tf.keras.layers.Dense(len(CLASSES), activation="softmax")(z)
model = tf.keras.Model(inputs, outputs)
model.compile(
    optimizer=tf.keras.optimizers.Adam(1e-3),
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"],
)
model.fit(x, y, epochs=30, batch_size=4, verbose=2)
model.save(ROOT / "keras_model.h5")
(ROOT / "labels.txt").write_text("0 Cats\n1 Dogs\n", encoding="utf-8")
print("Saved keras_model.h5 and labels.txt")
