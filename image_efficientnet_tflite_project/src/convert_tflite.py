# CONVERTER — Takes your saved model and converts it to TFLite format for mobile apps. Also applies quantization (INT8)
#             which makes the model 4x smaller and faster on phones with minimal accuracy loss.



# convert_tflite.py — Convert to mobile-ready TFLite
# Command: python src/convert_tflite.py

import tensorflow as tf, numpy as np
from config import *

print("📦 Loading saved model...")
model = tf.saved_model.load(SAVED_MODEL_DIR)

# ── Option A: Standard conversion (larger, more accurate) ──
converter = tf.lite.TFLiteConverter.from_saved_model(SAVED_MODEL_DIR)
tflite_model = converter.convert()

# ── Option B: INT8 Quantization (recommended for mobile) ──
# Makes file ~4x smaller, runs faster, uses less battery
converter.optimizations = [tf.lite.Optimize.DEFAULT]

# Load a small sample of your data for calibration
def representative_data_gen():
    dataset = tf.keras.utils.image_dataset_from_directory(
        VAL_DIR, image_size=(IMG_SIZE, IMG_SIZE), batch_size=1)
    for images, _ in dataset.take(100):  # Use 100 samples
        yield [tf.cast(images, tf.float32) / 255.0]

converter.representative_dataset = representative_data_gen
converter.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
converter.inference_input_type  = tf.uint8
converter.inference_output_type = tf.uint8

tflite_model = converter.convert()

# Save .tflite file
with open(TFLITE_PATH, "wb") as f:
    f.write(tflite_model)

size_mb = len(tflite_model) / 1_000_000
print(f"✅ TFLite model saved: {TFLITE_PATH}")
print(f"📊 Model size: {size_mb:.2f} MB")
print(f"🏷️  Labels file: {LABELS_PATH}")
print("\n🎉 Ready to integrate into Android or iOS!")