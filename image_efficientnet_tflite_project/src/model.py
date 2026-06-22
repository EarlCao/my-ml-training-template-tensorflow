# MODEL FILE - Builds your EfficientNet model. Uses Transfer Learning: takes EfficientNetB0
#              pre-trained on 1M images (ImageNet), freezes those layers, then adds YOUR
#              custom classification head on top.



# model.py — Build the EfficientNet model

import tensorflow as tf
from config import *

def build_model():
    # Load EfficientNetB0 — already trained on 1 million images!
    # include_top=False means we remove its original classifier
    base_model = tf.keras.applications.EfficientNetB0(
        include_top=False,
        weights="imagenet",        # Use pre-trained weights
        input_shape=(IMG_SIZE, IMG_SIZE, 3)
    )

    # FREEZE base model — don't change its learned weights yet
    base_model.trainable = False

    # Build full model
    inputs = tf.keras.Input(shape=(IMG_SIZE, IMG_SIZE, 3))
    x = base_model(inputs, training=False)
    x = tf.keras.layers.GlobalAveragePooling2D()(x)  # Flatten features
    x = tf.keras.layers.Dropout(0.3)(x)               # Prevent overfitting
    outputs = tf.keras.layers.Dense(NUM_CLASSES, activation="softmax")(x)

    model = tf.keras.Model(inputs, outputs)

    model.compile(
        optimizer=tf.keras.optimizers.Adam(LEARNING_RATE),
        loss="categorical_crossentropy",
        metrics=["accuracy"]
    )
    return model, base_model

def unfreeze_model(model, base_model):
    # FINE-TUNING: Unfreeze top layers of EfficientNet for more accuracy
    base_model.trainable = True
    # Only unfreeze last 20 layers
    for layer in base_model.layers[:-20]:
        layer.trainable = False

    model.compile(
        optimizer=tf.keras.optimizers.Adam(FINE_TUNE_LR),
        loss="categorical_crossentropy",
        metrics=["accuracy"]
    )
    return model