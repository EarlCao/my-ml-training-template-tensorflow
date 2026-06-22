# DATA LOADER - Reads your 150k images from disk, resizes them to 224x224, applies data
#               argumentation (flips, rotations) to make the model more robust, and 
#               creates efficient batches.



# data_loader.py - Load and prepare your images
import tensorflow as tf
from config import *

def get_datasets():
    # Argumentation = randomly flip/rotate images to help model generalize
    train_aug = tf.keras.Sequential([
        tf.keras.layers.RandomFlip("horizontal"),
        tf.keras.layers.RandomRotation(0.1),
        tf.keras.layers.RandomZoom(0.1),
    ])

    def preprocess(image, label):
        # Normalize pixels from 0-255 to 0-1 range
        image = tf.cast(image, tf.float32) / 255.0
        return image, label
    
    # Load from folder structure automatically
    train_ds = tf.keras.utils.image_dataset_from_directory(
        TRAIN_DIR,
        image_size=(IMG_SIZE, IMG_SIZE),
        batch_size=BATCH_SIZE,
        label_mode="categorical"   # One-hot encoding
    )
    val_ds = tf.keras.utils.image_dataset_from_directory(
        VAL_DIR,
        image_size=(IMG_SIZE, IMG_SIZE),
        batch_size=BATCH_SIZE,
        label_mode="categorical"
    )

    # Save class names for labels.txt
    class_names = train_ds.class_names

    # Apply preprocessing + cache in memory for speed
    train_ds = train_ds.map(preprocess).cache().shuffle(1000).prefetch(tf.data.AUTOTUNE)
    val_ds   = val_ds.map(preprocess).cache().prefetch(tf.data.AUTOTUNE)