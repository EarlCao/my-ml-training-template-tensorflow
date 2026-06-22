#  EVALUATE — Tests your trained model on the test set and shows accuracy, confusion matrix, and per-class precision/recall. 
#             Run this AFTER training to get final performance numbers.



# evaluate.py — Test your model's final performance
# Command: python src/evaluate.py

import tensorflow as tf
import numpy as np, os
from config import *

# Load test dataset
test_ds = tf.keras.utils.image_dataset_from_directory(
    TEST_DIR,
    image_size=(IMG_SIZE, IMG_SIZE),
    batch_size=BATCH_SIZE,
    label_mode="categorical"
)
test_ds = test_ds.map(lambda x, y: (tf.cast(x, tf.float32)/255.0, y))
class_names = test_ds.class_names

# Load trained model
model = tf.keras.models.load_model(SAVED_MODEL_DIR)

# Evaluate
results = model.evaluate(test_ds)
print(f"\n✅ Test Accuracy: {results[1]*100:.2f}%")
print(f"   Test Loss:     {results[0]:.4f}")

# Per-class breakdown
y_true, y_pred = [], []
for images, labels in test_ds:
    preds = model.predict(images, verbose=0)
    y_true.extend(np.argmax(labels.numpy(), axis=1))
    y_pred.extend(np.argmax(preds, axis=1))

print("\n📊 Per-class accuracy:")
for i, name in enumerate(class_names):
    mask = np.array(y_true) == i
    acc  = np.mean(np.array(y_pred)[mask] == i) * 100
    print(f"   {name:15s}: {acc:.1f}%")